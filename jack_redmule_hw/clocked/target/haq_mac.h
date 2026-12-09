/* Per-job W4A4/W8A8 on a RedMulE with the mixed configuration extension.
 * Included in main.c to share the SDK startup, graph and tile barriers. */
#ifdef __riscv
#include "utils/redmule_isa_utils.h"
#endif

/* HAQ_FP16: the FP16 path (mac_part_fp16), for the all-FP16 policy. Integer policies leave
 * it out, so that their MAC code is compiled exactly as in the in-FMA integer runs. */
#if defined(HAQ_SELFTEST) && !defined(HAQ_FP16)
#define HAQ_FP16
#endif

static int diagnostics;

/* IEEE binary16 helpers for the FP16 mode (integer_mode 0), round to nearest
 * even: the rounding of RedMulE's FP16 FMA and of NumPy's astype(float16). */
__attribute__((unused)) static uint16_t half_from_float(float value)
{
    union { float value; uint32_t raw; } in = {.value = value};
    const uint32_t sign = (in.raw >> 16) & 0x8000u, mag = in.raw & 0x7fffffffu;
    if (mag >= 0x7f800000u)                      /* infinity or NaN */
        return (uint16_t)(sign | 0x7c00u | (mag > 0x7f800000u ? 0x200u : 0u));
    if (mag >= 0x477ff000u)                      /* rounds to 65536 or more */
        return (uint16_t)(sign | 0x7c00u);
    if (mag >= 0x38800000u) {                    /* normal binary16 */
        uint32_t half = (mag - 0x38000000u) >> 13, rest = mag & 0x1fffu;
        half += rest > 0x1000u || (rest == 0x1000u && (half & 1u));
        return (uint16_t)(sign | half);
    }
    if (mag < 0x33000000u)                       /* below 2^-25: rounds to zero */
        return (uint16_t)sign;
    const uint32_t shift = 126u - (mag >> 23), mant = (mag & 0x7fffffu) | 0x800000u;
    uint32_t half = mant >> shift;
    const uint32_t rest = mant & ((1u << shift) - 1u), tie = 1u << (shift - 1u);
    half += rest > tie || (rest == tie && (half & 1u));
    return (uint16_t)(sign | half);              /* subnormal; 1024 is the smallest normal */
}

__attribute__((unused)) static float float_from_half(uint16_t half)
{
    uint32_t sign = (uint32_t)(half & 0x8000u) << 16, exponent = (half >> 10) & 0x1fu,
             mant = half & 0x3ffu, raw;
    if (exponent == 0x1fu)
        raw = sign | 0x7f800000u | (mant << 13);
    else if (exponent)
        raw = sign | ((exponent + 112u) << 23) | (mant << 13);
    else if (!mant)
        raw = sign;
    else {                                       /* subnormal: normalize */
        uint32_t biased = 113u;
        while (!(mant & 0x400u)) { mant <<= 1; --biased; }
        raw = sign | (biased << 23) | ((mant & 0x3ffu) << 13);
    }
    union { uint32_t raw; float value; } out = {.raw = raw};
    return out.value;
}

#ifndef __riscv
/* Host model of one FP16 FMA step: the binary64 sum of an FP16 running sum and an
 * exact FP16 product rounds to the same binary16 value as the exact sum. */
static uint16_t half_from_double(double value)
{
    const uint16_t sign = signbit(value) ? 0x8000u : 0u;
    double magnitude = fabs(value);
    if (isnan(value)) return (uint16_t)(sign | 0x7e00u);
    if (magnitude == 0.0) return sign;
    int e;
    frexp(magnitude, &e);
    int exponent = e - 1;
    if (exponent < -14)
        return (uint16_t)(sign | (uint16_t)nearbyint(ldexp(magnitude, 24)));
    double mant = nearbyint(ldexp(magnitude, 10 - exponent));
    if (mant == 2048.0) { mant = 1024.0; ++exponent; }
    if (exponent > 15) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((unsigned)(exponent + 15) << 10) | ((unsigned)mant - 1024u));
}
#endif

/* One RedMulE job. The launch keeps the form of the in-FMA runs' firmware (haqv3f-*,
 * fp16-all16-s0) so that GCC inlines it and compiles the MAC loops as it did there: a
 * larger launch (sign bits computed apart, an mcnfig3 write per job) made GCC keep it out
 * of line and compile mac_part differently, which moved the network's cycles by -1.3%
 * (FP16) to +9% (all W8A8) with the same RedMulE work.
 *
 * HAQ_OUTSHIFT (dual-path only, one job per block): out_shift sets the output stage,
 * out = sat16(floor(acc/2^out_shift + 1/2)), through mcnfig3.jack_shift. Without it,
 * mcnfig3 is never written and keeps its reset value 0 in every context. */
#ifdef HAQ_OUTSHIFT
static void haq_launch_shift(unsigned bits, uint16_t *weights, uint16_t *inputs, int16_t *out,
                             unsigned m, unsigned k, unsigned n, unsigned out_shift)
#else
static void haq_launch(unsigned bits, uint16_t *weights, uint16_t *inputs, int16_t *out,
                       unsigned m, unsigned k, unsigned n)
#endif
{
#ifdef __riscv
#ifdef HAQ_DUALPATH
    /* Dual-path RedMulE (dual_path_redmule_2026-12-08): mcnfig1.jack_fmt[29:27] 3 = INT8
     * x2, 4 = INT4 x4, 0 = FP16 FMA; [30] X (weights) signed, [31] W (activation codes)
     * signed: 0, the codes are unsigned. INT32 partial sums inside the engine. */
#ifdef HAQ_FP16
    const uint32_t mode = bits == 4 ? 0xcu : bits == 8 ? 0xbu : 0u;   /* [30:27] */
#else
    const uint32_t mode = bits == 4 ? 0xcu : 0xbu;
#endif
#else
#ifdef HAQ_FP16
    const uint32_t mode = bits == 4 ? 1u : bits == 8 ? 2u : 0u;   /* 16: FP16 FMA */
#else
    const uint32_t mode = bits == 4 ? 1u : 2u;
#endif
#endif
    asm volatile("fence rw, rw" ::: "memory");
    while ((int32_t)HWPE_READ(REDMULE_ACQUIRE) < 0) {}
    HWPE_WRITE((n << 16) | m, REDMULE_MCFG0_PTR);
    HWPE_WRITE((mode << 27) | (1u << 25) | (1u << 23) | (1u << 20) | k,
               REDMULE_MCFG1_PTR);
    HWPE_WRITE(0, REDMULE_MCFG2_PTR);
#if defined(HAQ_OUTSHIFT) && defined(HAQ_DUALPATH)
    HWPE_WRITE(out_shift << 16, 0x3C);           /* mcnfig3: jack_shift, w_cols_offset 0 */
#endif
    redmule_mm_marith((uintptr_t)out, (uintptr_t)inputs, (uintptr_t)weights);
    redmule_mm_commit_trigger();
    if (!eu_redmule_wait(WFE))
        fail("mixed_gemm_wait", bits);
    asm volatile("fence rw, rw" ::: "memory");
#else
    if (bits == 16) {
        /* Y = +0, then one rounded FMA per reduction element in K order. */
        for (unsigned r = 0; r < m; ++r)
            for (unsigned c = 0; c < n; ++c) {
                uint16_t acc = 0;
                for (unsigned j = 0; j < k; ++j)
                    acc = half_from_double((double)float_from_half(acc) +
                                           (double)float_from_half(weights[r*k+j]) *
                                           (double)float_from_half(inputs[j*n+c]));
                out[r*n+c] = (int16_t)acc;
            }
        return;
    }
    unsigned mask = (1u << bits) - 1;
    for (unsigned r = 0; r < m; ++r)
        for (unsigned c = 0; c < n; ++c) {
            int32_t sum = 0;
            for (unsigned j = 0; j < k; ++j) {
                uint16_t w = weights[r*k+j], a = inputs[j*n+c];
                for (unsigned shift = 0; shift < 16; shift += bits) {
                    int value = (w >> shift) & mask;
                    if ((unsigned)value > mask / 2) value -= (1 << bits);
                    sum += value * (int)((a >> shift) & mask);
                }
            }
#ifdef HAQ_OUTSHIFT
            if (out_shift) {                     /* the dual-path output stage */
                int64_t q = ((int64_t)sum + (INT64_C(1) << (out_shift - 1))) >> out_shift;
                sum = q > INT16_MAX ? INT16_MAX : q < INT16_MIN ? INT16_MIN : (int32_t)q;
            }
#endif
            if (sum < INT16_MIN || sum > INT16_MAX) abort();
            out[r*n+c] = (int16_t)sum;
        }
#endif
}

#ifdef HAQ_OUTSHIFT
static void haq_launch(unsigned bits, uint16_t *weights, uint16_t *inputs, int16_t *out,
                       unsigned m, unsigned k, unsigned n)
{
    haq_launch_shift(bits, weights, inputs, out, m, k, n, 0);
}
#endif

/* Same kernel and buffers across two consecutive precision changes. */
static int accelerator_check(void)
{
    uint16_t *w = scratch_base(), *a = w + 256;
    int16_t *c = (int16_t *)(a + 256);
    const unsigned modes[] = {4, 8, 4};
    for (unsigned i = 0; i < 3; ++i) {
        unsigned bits = modes[i];
        memset(w, 0, 256 * sizeof(*w));
        memset(a, 0, 256 * sizeof(*a));
        memset(c, 0, 256 * sizeof(*c));
        /* Same input words have different signed products in the two modes. */
        for (unsigned k = 0; k < 16; ++k) {
            w[k*16+k] = 0x01fe;
            a[k*16+k] = 0x0a13;
        }
        haq_launch(bits, w, a, c, 16, 16, 16);
        for (unsigned r = 0; r < 16; ++r)
            for (unsigned col = 0; col < 16; ++col) {
                int expected = r == col ? (bits == 4 ? 3 : -28) : 0;
                if (c[r*16+col] != expected) return 1;
            }
    }
    return 0;
}

#ifdef HAQ_SELFTEST
/* RTL self-test of the integer modes on the network's job shapes. Each weight
 * row has one nonzero lane in each 16-word K tile, so the exact result is a
 * short sum that is cheap to check on the core, and partial sums must carry
 * across every K tile and every N column tile. */
static unsigned haq_sweep(void)
{
    static const unsigned shapes[][3] = {   /* m, k, n */
        {16, 16, 64}, {16, 32, 16}, {16, 32, 64}, {16, 48, 16}, {16, 48, 64},
        {32, 48, 64}, {32, 64, 64}, {64, 144, 64}, {16, 64, 16},
    };
    uint16_t *w = scratch_base();
    uint32_t state = 12345u;
    unsigned total = 0;
    for (unsigned b = 0; b < 2; ++b) {
        const unsigned bits = b ? 8 : 4, lanes = 16 / bits, mask = (1u << bits) - 1;
        for (unsigned s = 0; s < sizeof(shapes) / sizeof(*shapes); ++s) {
            const unsigned m = shapes[s][0], k = shapes[s][1], n = shapes[s][2];
            uint16_t *a = w + m*k;
            int16_t *c = (int16_t *)(a + k*n);
            memset(w, 0, m*k*sizeof(*w));
            for (unsigned i = 0; i < k*n; ++i) {
                state = state * 1664525u + 1013904223u;
                a[i] = (uint16_t)(state >> 16);
            }
            for (unsigned r = 0; r < m; ++r)
                for (unsigned tile = 0; tile*16 < k; ++tile) {
                    unsigned j = tile*16 + (r*5 + tile*3) % 16, lane = (r + tile) % lanes;
                    int value = (int)((r + tile) % 7) + 1;
                    if ((r + tile) & 1) value = -value;
                    w[r*k+j] |= (uint16_t)(((unsigned)value & mask) << (lane*bits));
                }
            memset(c, 0, m*n*sizeof(*c));
            haq_launch(bits, w, a, c, m, k, n);
            unsigned bad = 0, first = 0;
            int got = 0, want = 0;
            for (unsigned r = 0; r < m; ++r)
                for (unsigned col = 0; col < n; ++col) {
                    int32_t sum = 0;
                    for (unsigned tile = 0; tile*16 < k; ++tile) {
                        unsigned j = tile*16 + (r*5 + tile*3) % 16, lane = (r + tile) % lanes;
                        int value = (int)((r + tile) % 7) + 1;
                        if ((r + tile) & 1) value = -value;
                        sum += value * (int)((a[j*n+col] >> (lane*bits)) & mask);
                    }
                    if (c[r*n+col] != sum) {
                        if (!bad) { first = r*n+col; got = c[r*n+col]; want = sum; }
                        ++bad;
                    }
                }
            printf("HAQ_SWEEP bits=%u m=%u k=%u n=%u bad=%u first=%u got=%d want=%d\n",
                   bits, m, k, n, bad, first, got, want);
            total += bad;
        }
    }
    return total;
}

/* FP16 mode on the network's job shapes with pseudo-random FP16 operands of
 * 2^-5 .. 2^3 and both signs. The core cannot reproduce FP16 FMA chains cheaply,
 * so the output hashes are compared offline with fp16_model.py selftest. */
static uint16_t sweep_half(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    const uint32_t s = *state;
    return (uint16_t)(((s >> 16) & 0x8000u) | ((10u + ((s >> 24) & 7u)) << 10) | ((s >> 8) & 0x3ffu));
}

static void fp16_sweep(void)
{
    static const unsigned shapes[][3] = {   /* m, k, n; same order as fp16_model.py */
        {16, 32, 64}, {16, 144, 64}, {32, 16, 64}, {32, 144, 64}, {32, 288, 64},
        {64, 32, 16}, {64, 288, 16}, {64, 576, 16}, {16, 64, 16},
    };
    uint16_t *w = scratch_base();
    uint32_t state = 2026u;
    for (unsigned s = 0; s < sizeof(shapes) / sizeof(*shapes); ++s) {
        const unsigned m = shapes[s][0], k = shapes[s][1], n = shapes[s][2];
        uint16_t *a = w + m*k, *c = a + k*n;
        for (unsigned i = 0; i < m*k; ++i) w[i] = sweep_half(&state);
        for (unsigned i = 0; i < k*n; ++i) a[i] = sweep_half(&state);
        memset(c, 0, m*n*sizeof(*c));
        haq_launch(16, w, a, (int16_t *)c, m, k, n);
        uint32_t hash = UINT32_C(2166136261);
        for (unsigned i = 0; i < m*n; ++i) hash = (hash ^ c[i]) * UINT32_C(16777619);
        printf("HAQ_SWEEP16 m=%u k=%u n=%u hash=%x c0=%x c1=%x\n", m, k, n, hash, c[0], c[1]);
    }
}
#endif

static uint8_t haq_code(float value, unsigned bits, const uint32_t *cutoffs)
{
    union { float value; uint32_t raw; } input = {.value=value};
    if (input.raw >> 31) return 0;
    unsigned code = 0;
    for (unsigned step = 1u << (bits-1); step; step >>= 1)
        if (input.raw >= cutoffs[code + step - 1]) code += step;
    return (uint8_t)code;
}

static unsigned char haq_layer_bits[30];

/* Per node: busy = this hart's compute and checks, layer = until the barrier. */
static void haq_report(unsigned hart)
{
    for (unsigned i = 0; i < 30; ++i)
        if (haq_layer_bits[i])
            printf("HAQ_NODE hart=%u node=%u bits=%u busy=%u layer=%u bad=%u\n", hart, i,
                   haq_layer_bits[i], stats[hart][i].redmule, stats[hart][i].post,
                   stats[hart][i].checks_failed);
}

#ifndef HAQ_HARTS
#define HAQ_HARTS NUM_HARTS
#endif
#define HAQ_BLOCK 64

#ifdef HAQ_FP16
/* FP16 share of a MAC node, the same structure as the integer path below: each
 * input value is rounded to FP16 once into a zero-padded plane, then gathered
 * into one RedMulE FP16 job per block of 64 output positions (one value per
 * 16-bit word, K = whole padded reduction). RedMulE returns FP16 sums, which the
 * core widens to FP32 and adds the bias to. Hashes cover the FP16 result bits. */
static unsigned mac_part_fp16(const mac_layer_t *l, const float *input, float *output, unsigned hart)
{
    const unsigned row_start = hart * l->output_height / HAQ_HARTS;
    const unsigned row_end = (hart+1) * l->output_height / HAQ_HARTS;
    const unsigned first = row_start * l->output_width, end = row_end * l->output_width;
    if (end <= first)
        return 0;
    const unsigned kernel_area = l->kernel_height * l->kernel_width;
    const unsigned depth = l->input_channels * kernel_area;
    const unsigned image_area = l->output_height * l->output_width;
    const unsigned top = row_start * l->stride_height;
    const unsigned rows = (row_end-1) * l->stride_height + l->kernel_height - top;
    const unsigned width = (l->output_width-1) * l->stride_width + l->kernel_width;
    const unsigned area = rows * width;
    const unsigned k = l->packed_width;          /* FP16 values per weight row, multiple of 16 */
    uint16_t *plane = scratch_base();
    uint32_t *base = (uint32_t *)(plane + ((l->input_channels * area + 15u) & ~15u));
    uint32_t *where = base + depth;
    uint16_t *w = (uint16_t *)(where + HAQ_BLOCK);
    uint16_t *a = w + l->padded_rows*k;
    uint16_t *c = a + k*HAQ_BLOCK;
    uint32_t hash[64];
    for (unsigned ch = 0; ch < l->output_channels; ++ch) hash[ch] = UINT32_C(2166136261);

    for (unsigned ch = 0; ch < l->input_channels; ++ch)
        for (unsigned r = 0; r < rows; ++r) {
            uint16_t *dst = plane + (ch*rows + r) * width;
            int y = (int)(top + r) - (int)l->pad_top;
            if (y < 0 || (unsigned)y >= l->input_height) {
                memset(dst, 0, width * sizeof(*dst));
                continue;
            }
            const float *src = input + (ch*l->input_height + (unsigned)y) * l->input_width;
            for (unsigned col = 0; col < width; ++col) {
                int x = (int)col - (int)l->pad_left;
                dst[col] = x >= 0 && (unsigned)x < l->input_width ? half_from_float(src[x]) : 0;
            }
        }
    for (unsigned d = 0; d < depth; ++d) {
        unsigned ch = d / kernel_area, s = d % kernel_area;
        base[d] = (ch*rows + s / l->kernel_width) * width + s % l->kernel_width;
    }

    unsigned y = row_start, x = 0;
    for (unsigned start = first; start < end; start += HAQ_BLOCK) {
        unsigned count = end-start < HAQ_BLOCK ? end-start : HAQ_BLOCK;
        unsigned n = (count + 15u) & ~15u;
        for (unsigned pos = 0; pos < count; ++pos) {
            where[pos] = (y - row_start) * l->stride_height * width + x * l->stride_width;
            if (++x == l->output_width) { x = 0; ++y; }
        }
        memcpy(w, l->weights, l->padded_rows*k*sizeof(*w));
        memset(a, 0, k*n*sizeof(*a));
        for (unsigned j = 0; j < depth; ++j) {
            uint16_t *dst = a + j*n;
            const uint16_t *src = plane + base[j];
            for (unsigned pos = 0; pos < count; ++pos)
                dst[pos] = src[where[pos]];
        }
        memset(c, 0, l->padded_rows*n*sizeof(*c));
        haq_launch(16, w, a, (int16_t *)c, l->padded_rows, k, n);
        for (unsigned ch = 0; ch < l->output_channels; ++ch) {
            const float bias = l->bias[ch];
            const uint16_t *row = c + ch*n;
            float *dst = output + ch*image_area + start;
            uint32_t h = hash[ch];
            for (unsigned pos = 0; pos < count; ++pos) {
                h = (h ^ (uint32_t)row[pos]) * UINT32_C(16777619);
                dst[pos] = float_from_half(row[pos]) + bias;
            }
            hash[ch] = h;
        }
    }
    unsigned failed = 0, slot = HAQ_HARTS == 4 ? (hart+1)*l->output_channels : 0;
    for (unsigned ch = 0; ch < l->output_channels; ++ch)
        failed += hash[ch] != l->expected_accum[slot+ch];
    return failed;
}
#endif

#ifdef HAQ_HWC
/* Step 2: one hart's share of a MAC node with a packed HWC code plane.
 * Each input value of the hart's receptive field is quantized once, and the codes of
 * `lanes` consecutive channels of one pixel are packed into one 16-bit word right away
 * (channels padded to a multiple of `lanes` with code 0). The fixture (--hwc) orders K as
 * kernel position outer, channel inner, so every RedMulE operand word is one plane word:
 * im2col copies whole words, as the FP16 path does, and nothing is packed per element. */
static unsigned mac_part_hwc(const mac_layer_t *l, const float *input, float *output, unsigned hart)
{
    const unsigned bits = l->bits, lanes = 16 / bits;
    const unsigned row_start = hart * l->output_height / HAQ_HARTS;
    const unsigned row_end = (hart+1) * l->output_height / HAQ_HARTS;
    const unsigned first = row_start * l->output_width, end = row_end * l->output_width;
    if (end <= first)
        return 0;
    const unsigned kernel_area = l->kernel_height * l->kernel_width;
    const unsigned groups = (l->input_channels + lanes - 1) / lanes;   /* words per pixel */
    const unsigned total = kernel_area * groups;                       /* K in words */
    const unsigned image_area = l->output_height * l->output_width;
    const unsigned input_area = l->input_height * l->input_width;
    const uint32_t plane_mask = (1u << l->plane_bits) - 1;
    uint32_t lane_mask = 0;                     /* plane_mask in every lane of a word */
    for (unsigned lane = 0; lane < lanes; ++lane) lane_mask |= plane_mask << (lane * bits);
    const unsigned top = row_start * l->stride_height;
    const unsigned rows = (row_end-1) * l->stride_height + l->kernel_height - top;
    const unsigned width = (l->output_width-1) * l->stride_width + l->kernel_width;
    int32_t *sums = (int32_t *)scratch_base();
    uint16_t *plane = (uint16_t *)(sums + HAQ_BLOCK * l->padded_rows);
    uint32_t *base = (uint32_t *)(plane + ((rows * width * groups + 1u) & ~1u));
    uint32_t *where = base + total;
    uint32_t *cutoffs = where + HAQ_BLOCK;  /* L1 copy: avoids L2 loads per value */
    uint16_t *w = (uint16_t *)(cutoffs + 256);
    memcpy(cutoffs, l->activation_cutoffs, ((1u << bits) - 1) * sizeof(*cutoffs));
    uint32_t hash[64];
    for (unsigned ch = 0; ch < l->output_channels; ++ch) hash[ch] = UINT32_C(2166136261);

    /* Quantize and pack once per pixel: plane[(r*width + col)*groups + g]. */
    for (unsigned r = 0; r < rows; ++r) {
        uint16_t *dst = plane + r * width * groups;
        int y = (int)(top + r) - (int)l->pad_top;
        if (y < 0 || (unsigned)y >= l->input_height) {
            memset(dst, 0, width * groups * sizeof(*dst));
            continue;
        }
        for (unsigned col = 0; col < width; ++col, dst += groups) {
            int x = (int)col - (int)l->pad_left;
            if (x < 0 || (unsigned)x >= l->input_width) {
                for (unsigned g = 0; g < groups; ++g) dst[g] = 0;
                continue;
            }
            const float *src = input + (unsigned)y * l->input_width + (unsigned)x;
            unsigned ch = 0;
            for (unsigned g = 0; g < groups; ++g) {
                uint32_t word = 0;
                for (unsigned lane = 0; lane < lanes; ++lane, ++ch)
                    if (ch < l->input_channels)
                        word |= (uint32_t)haq_code(src[ch * input_area], bits, cutoffs) << (lane * bits);
                dst[g] = (uint16_t)word;
            }
        }
    }
    /* Plane offset of K word j: kernel position s = j / groups, channel group g = j % groups. */
    for (unsigned j = 0; j < total; ++j) {
        unsigned s = j / groups, g = j % groups;
        base[j] = ((s / l->kernel_width) * width + s % l->kernel_width) * groups + g;
    }

    unsigned y = row_start, x = 0;
    for (unsigned start = first; start < end; start += HAQ_BLOCK) {
        unsigned count = end-start < HAQ_BLOCK ? end-start : HAQ_BLOCK;
        unsigned n = (count + 15u) & ~15u;
        unsigned cells = n * l->padded_rows;
        for (unsigned pos = 0; pos < count; ++pos) {
            where[pos] = ((y - row_start) * l->stride_height * width + x * l->stride_width) * groups;
            if (++x == l->output_width) { x = 0; ++y; }
        }
        memset(sums, 0, cells * sizeof(*sums));
        unsigned begin = 0;
        for (unsigned group = 0; group < l->chunks; ++group) {
            unsigned stop = l->ends[group], words = stop-begin, k = (words+15u) & ~15u;
            uint16_t *a = w + l->padded_rows*k;
            int16_t *c = (int16_t *)(a + k*n);
            memset(w, 0, l->padded_rows*k*sizeof(*w));
            for (unsigned ch = 0; ch < l->output_channels; ++ch)
                memcpy(w+ch*k, l->weights+ch*l->packed_width+begin, words*sizeof(*w));
            for (unsigned shift = 0; shift < bits; shift += l->plane_bits) {
                if (count < n)
                    memset(a, 0, k*n*sizeof(*a));
                else
                    memset(a + words*n, 0, (k-words)*n*sizeof(*a));
                for (unsigned j = 0; j < words; ++j) {
                    uint16_t *dst = a + j*n;
                    const uint16_t *src = plane + base[begin+j];
                    if (l->plane_bits == bits)
                        for (unsigned pos = 0; pos < count; ++pos)
                            dst[pos] = src[where[pos]];
                    else
                        for (unsigned pos = 0; pos < count; ++pos)
                            dst[pos] = (uint16_t)((src[where[pos]] >> shift) & lane_mask);
                }
                memset(c, 0, cells*sizeof(*c));
#ifdef HAQ_OUTSHIFT
                haq_launch_shift(bits, w, a, c, l->padded_rows, k, n, l->out_shift);
                for (unsigned i = 0; i < cells; ++i)
                    sums[i] += (int32_t)c[i] * (int32_t)(1u << (shift + l->out_shift));
#else
                haq_launch(bits, w, a, c, l->padded_rows, k, n);
                for (unsigned i = 0; i < cells; ++i) sums[i] += (int32_t)c[i] * (1 << shift);
#endif
            }
            begin = stop;
        }
        for (unsigned ch = 0; ch < l->output_channels; ++ch) {
            const float scale = l->scales[ch], bias = l->bias[ch], correction = l->correction[ch];
            const int32_t *row = sums + ch*n;
            float *dst = output + ch*image_area + start;
            uint32_t h = hash[ch];
            for (unsigned pos = 0; pos < count; ++pos) {
                h = (h ^ (uint32_t)row[pos]) * UINT32_C(16777619);
                dst[pos] = ((float)row[pos]*scale+bias)+correction;
            }
            hash[ch] = h;
        }
    }
    unsigned failed = 0, slot = HAQ_HARTS == 4 ? (hart+1)*l->output_channels : 0;
    for (unsigned ch = 0; ch < l->output_channels; ++ch)
        failed += hash[ch] != l->expected_accum[slot+ch];
    return failed;
}
#endif

/* One hart's share of a MAC node: output rows [row_start, row_end).
 * Each input value in the hart's receptive field is quantized once into a
 * zero-padded code plane. The RedMulE operands are then packed from that plane
 * through precomputed offsets, so the per-element loops have no division and
 * no quantization. Returns the number of channel hashes that differ from the
 * Python model. */
static unsigned mac_part(const mac_layer_t *l, const float *input, float *output, unsigned hart)
{
#ifdef HAQ_FP16
    if (l->bits == 16)
        return mac_part_fp16(l, input, output, hart);
#endif
#ifdef HAQ_HWC
    return mac_part_hwc(l, input, output, hart);
#endif
    const unsigned bits = l->bits, lanes = 16 / bits;
    const unsigned row_start = hart * l->output_height / HAQ_HARTS;
    const unsigned row_end = (hart+1) * l->output_height / HAQ_HARTS;
    const unsigned first = row_start * l->output_width, end = row_end * l->output_width;
    if (end <= first)
        return 0;
    const unsigned kernel_area = l->kernel_height * l->kernel_width;
    const unsigned depth = l->input_channels * kernel_area;
    const unsigned image_area = l->output_height * l->output_width;
    const unsigned plane_mask = (1u << l->plane_bits) - 1;
    /* Padded input window: rows from row_start*stride, every padded column. */
    const unsigned top = row_start * l->stride_height;
    const unsigned rows = (row_end-1) * l->stride_height + l->kernel_height - top;
    const unsigned width = (l->output_width-1) * l->stride_width + l->kernel_width;
    const unsigned area = rows * width;
    int32_t *sums = (int32_t *)scratch_base();
    uint8_t *codes = (uint8_t *)(sums + HAQ_BLOCK * l->padded_rows);
    uint32_t *base = (uint32_t *)(codes + ((l->input_channels * area + 3u) & ~3u));
    uint32_t *where = base + depth;
    uint32_t *cutoffs = where + HAQ_BLOCK;  /* L1 copy: avoids L2 loads per value */
    uint16_t *w = (uint16_t *)(cutoffs + 256);
    memcpy(cutoffs, l->activation_cutoffs, ((1u << bits) - 1) * sizeof(*cutoffs));
    uint32_t hash[64];
    for (unsigned ch = 0; ch < l->output_channels; ++ch) hash[ch] = UINT32_C(2166136261);

    for (unsigned ch = 0; ch < l->input_channels; ++ch)
        for (unsigned r = 0; r < rows; ++r) {
            uint8_t *dst = codes + (ch*rows + r) * width;
            int y = (int)(top + r) - (int)l->pad_top;
            if (y < 0 || (unsigned)y >= l->input_height) {
                memset(dst, 0, width);
                continue;
            }
            const float *src = input + (ch*l->input_height + (unsigned)y) * l->input_width;
            for (unsigned col = 0; col < width; ++col) {
                int x = (int)col - (int)l->pad_left;
                dst[col] = x >= 0 && (unsigned)x < l->input_width
                         ? haq_code(src[x], bits, cutoffs) : 0;
            }
        }
#ifdef JACK_DIAGNOSTICS
    {   /* Compare with a native HAQ_HARTS=4 build to locate the first divergence. */
        uint32_t code_hash = UINT32_C(2166136261), float_hash = UINT32_C(2166136261);
        for (unsigned i = 0; i < l->input_channels * area; ++i)
            code_hash = (code_hash ^ codes[i]) * UINT32_C(16777619);
        for (unsigned ch = 0; ch < l->input_channels; ++ch)
            for (unsigned r = 0; r < rows; ++r) {
                int y = (int)(top + r) - (int)l->pad_top;
                if (y < 0 || (unsigned)y >= l->input_height) continue;
                const uint32_t *src = (const uint32_t *)(input + (ch*l->input_height + (unsigned)y) * l->input_width);
                for (unsigned x = 0; x < l->input_width; ++x)
                    float_hash = (float_hash ^ src[x]) * UINT32_C(16777619);
            }
        printf("HAQ_INPUT node=%u hart=%u codes=%x floats=%x\n", l->index, hart, code_hash, float_hash);
    }
#endif
    for (unsigned d = 0; d < depth; ++d) {
        unsigned ch = d / kernel_area, s = d % kernel_area;
        base[d] = (ch*rows + s / l->kernel_width) * width + s % l->kernel_width;
    }

    unsigned y = row_start, x = 0;
    for (unsigned start = first; start < end; start += HAQ_BLOCK) {
        unsigned count = end-start < HAQ_BLOCK ? end-start : HAQ_BLOCK;
        unsigned n = (count + 15u) & ~15u;
        unsigned cells = n * l->padded_rows;
        for (unsigned pos = 0; pos < count; ++pos) {
            where[pos] = (y - row_start) * l->stride_height * width + x * l->stride_width;
            if (++x == l->output_width) { x = 0; ++y; }
        }
        memset(sums, 0, cells * sizeof(*sums));
        unsigned begin = 0;
        for (unsigned group = 0; group < l->chunks; ++group) {
            unsigned stop = l->ends[group], words = stop-begin, k = (words+15u) & ~15u;
            uint16_t *a = w + l->padded_rows*k;
            int16_t *c = (int16_t *)(a + k*n);
            memset(w, 0, l->padded_rows*k*sizeof(*w));
            for (unsigned ch = 0; ch < l->output_channels; ++ch)
                memcpy(w+ch*k, l->weights+ch*l->packed_width+begin, words*sizeof(*w));
            for (unsigned shift = 0; shift < bits; shift += l->plane_bits) {
#ifdef HAQ_PACKWORD
                /* Step 1: build each packed word in a register from its lanes' codes and
                 * store it once, instead of a load/OR/store per lane. Only the padding
                 * (rows past `words`, columns past `count`) still has to be cleared. */
                if (count < n)
                    memset(a, 0, k*n*sizeof(*a));
                else
                    memset(a + words*n, 0, (k-words)*n*sizeof(*a));
                for (unsigned j = 0; j < words; ++j) {
                    uint16_t *dst = a + j*n;
                    const uint8_t *src[4] = {0};
                    unsigned used = 0;
                    for (; used < lanes; ++used) {
                        const unsigned d = (begin+j)*lanes + used;
                        if (d >= depth) break;
                        src[used] = codes + base[d];
                    }
                    if (l->plane_bits == bits && lanes == 4 && used == 4) {
                        const uint8_t *s0 = src[0], *s1 = src[1], *s2 = src[2], *s3 = src[3];
                        for (unsigned pos = 0; pos < count; ++pos) {
                            const unsigned o = where[pos];
                            dst[pos] = (uint16_t)(s0[o] | s1[o] << 4 | s2[o] << 8 | s3[o] << 12);
                        }
                    } else if (l->plane_bits == bits && lanes == 2 && used == 2) {
                        const uint8_t *s0 = src[0], *s1 = src[1];
                        for (unsigned pos = 0; pos < count; ++pos) {
                            const unsigned o = where[pos];
                            dst[pos] = (uint16_t)(s0[o] | s1[o] << 8);
                        }
                    } else {   /* bit planes, or the last, partly filled word */
                        for (unsigned pos = 0; pos < count; ++pos) {
                            const unsigned o = where[pos];
                            uint32_t value = 0;
                            for (unsigned lane = 0; lane < used; ++lane)
                                value |= (uint32_t)((src[lane][o] >> shift) & plane_mask) << (lane * bits);
                            dst[pos] = (uint16_t)value;
                        }
                    }
                }
#else
                memset(a, 0, k*n*sizeof(*a));
                for (unsigned j = 0; j < words; ++j) {
                    uint16_t *dst = a + j*n;
                    for (unsigned lane = 0; lane < lanes; ++lane) {
                        unsigned d = (begin+j)*lanes + lane;
                        if (d >= depth) break;
                        const uint8_t *src = codes + base[d];
                        const unsigned place = lane * bits;
                        if (l->plane_bits == bits)
                            for (unsigned pos = 0; pos < count; ++pos)
                                dst[pos] |= (uint16_t)(src[where[pos]] << place);
                        else
                            for (unsigned pos = 0; pos < count; ++pos)
                                dst[pos] |= (uint16_t)(((src[where[pos]] >> shift) & plane_mask) << place);
                    }
                }
#endif
                memset(c, 0, cells*sizeof(*c));
#ifdef HAQ_OUTSHIFT
                /* One job per block: RedMulE returns round(acc / 2^out_shift). */
                haq_launch_shift(bits, w, a, c, l->padded_rows, k, n, l->out_shift);
                for (unsigned i = 0; i < cells; ++i)
                    sums[i] += (int32_t)c[i] * (int32_t)(1u << (shift + l->out_shift));
#else
                haq_launch(bits, w, a, c, l->padded_rows, k, n);
                for (unsigned i = 0; i < cells; ++i) sums[i] += (int32_t)c[i] * (1 << shift);
#endif
            }
            begin = stop;
        }
        for (unsigned ch = 0; ch < l->output_channels; ++ch) {
            const float scale = l->scales[ch], bias = l->bias[ch], correction = l->correction[ch];
            const int32_t *row = sums + ch*n;
            float *dst = output + ch*image_area + start;
            uint32_t h = hash[ch];
            for (unsigned pos = 0; pos < count; ++pos) {
                h = (h ^ (uint32_t)row[pos]) * UINT32_C(16777619);
                dst[pos] = ((float)row[pos]*scale+bias)+correction;
            }
            hash[ch] = h;
        }
    }
#ifdef JACK_DIAGNOSTICS
    {
        uint32_t out_hash = UINT32_C(2166136261);
        for (unsigned ch = 0; ch < l->output_channels; ++ch)
            for (unsigned i = first; i < end; ++i) {
                union { float value; uint32_t raw; } v = {.value = output[ch*image_area+i]};
                out_hash = (out_hash ^ v.raw) * UINT32_C(16777619);
            }
        printf("HAQ_OUTPUT node=%u hart=%u floats=%x\n", l->index, hart, out_hash);
    }
#endif
    unsigned failed = 0, slot = HAQ_HARTS == 4 ? (hart+1)*l->output_channels : 0;
    for (unsigned ch = 0; ch < l->output_channels; ++ch)
        failed += hash[ch] != l->expected_accum[slot+ch];
    return failed;
}

static void mac(const mac_layer_t *l, const float *input, float *output)
{
    const uint32_t layer_start = cycles();
    const unsigned hart = hart_id();
#if defined(__riscv) || HAQ_HARTS == NUM_HARTS
    stats[hart][l->index].checks_failed += mac_part(l, input, output, hart);
#else
    /* Native check of the multi-tile split: run every tile's share in turn. */
    for (unsigned h = 0; h < HAQ_HARTS; ++h)
        stats[hart][l->index].checks_failed += mac_part(l, input, output, h);
#endif
    stats[hart][l->index].redmule = cycles() - layer_start;
    sync_tiles();
    stats[hart][l->index].post = cycles() - layer_start;
    haq_layer_bits[l->index] = (unsigned char)l->bits;
#ifdef JACK_DIAGNOSTICS
    /* Progress only; diagnostic builds are not used for the latency table. */
    if (hart == 0)
        printf("HAQ_PROGRESS node=%u bits=%u layer=%u bad=%u\n", l->index, l->bits,
               stats[hart][l->index].post, stats[hart][l->index].checks_failed);
#endif
}

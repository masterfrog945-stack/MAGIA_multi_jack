#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __riscv
#include "tile.h"
#include "eventunit.h"
#include "fsync.h"
#include "redmule.h"
#else
#include <stdio.h>
#include <stdlib.h>
#define NUM_HARTS 1
#endif

typedef struct {
    unsigned index;
    unsigned input_channels, input_height, input_width;
    unsigned output_channels, output_height, output_width;
    unsigned kernel_height, kernel_width;
    unsigned stride_height, stride_width;
    unsigned pad_top, pad_left;
    unsigned padded_rows, packed_width;
    const uint32_t *activation_cutoffs;
    const uint16_t *weights;
    const float *scales, *bias, *correction;
    const uint32_t *expected_accum;
#ifdef HAQ_MIXED
    unsigned bits, plane_bits, chunks;
    const uint16_t *ends;
#ifdef HAQ_OUTSHIFT
    unsigned out_shift;     /* dual-path output stage shift, one job per block */
#endif
#endif
} mac_layer_t;

typedef struct {
    uint32_t pack, redmule, post;
    unsigned checks_failed;
} layer_stats_t;

static layer_stats_t stats[NUM_HARTS][30];
static int network_status;

#ifdef __riscv
/* RV32 newlib libm uses this entry point. */
static int math_error;

int *__errno(void)
{
    return &math_error;
}

static unsigned hart_id(void) { return get_hartid(); }

static void fail(const char *message, unsigned index)
{
    printf("JACK_ERROR hart=%u node=%u %s\n", hart_id(), index, message);
    *(volatile uint16_t *)0xccff0000u = 0x801u;
    for (;;)
        asm volatile("wfi");
}

static uint16_t *scratch_base(void)
{
    return (uint16_t *)(uintptr_t)(get_l1_base(hart_id()) + 0x20000u);
}

static void sync_tiles(void)
{
#if NUM_HARTS > 1
    asm volatile("fence rw, rw" ::: "memory");
    fsync_sync_global();
    if (!eu_fsync_wait(WFE))
        fail("wait_fsync", 0);
    asm volatile("fence rw, rw" ::: "memory");
#endif
}

static uint32_t cycles(void)
{
    return perf_get_cycles();
}

static void clock_marker(uint8_t marker)
{
    asm volatile("fence rw, rw" ::: "memory");
    *(volatile uint8_t *)(uintptr_t)PRINT_ADDR = marker;
    asm volatile("fence rw, rw" ::: "memory");
}

#ifndef HAQ_MIXED
static void launch(uint16_t *a, uint16_t *b, int16_t *c,
                   unsigned m, unsigned k, unsigned n, unsigned index)
{
    asm volatile("fence rw, rw" ::: "memory");
    if (redmule_gemm((uint32_t)(uintptr_t)a, (uint32_t)(uintptr_t)b,
                     (uint32_t)(uintptr_t)c, m, k, n) != 0 || !eu_redmule_wait(WFE))
        fail("redmule_gemm", index);
    asm volatile("fence rw, rw" ::: "memory");
}
#endif
#else
#ifdef HAQ_MIXED
_Alignas(4) static uint16_t native_scratch[448 * 1024];
#else
static uint16_t native_scratch[128 * 1024];
#endif

static unsigned hart_id(void) { return 0; }
static uint16_t *scratch_base(void) { return native_scratch; }
static void sync_tiles(void) {}
static uint32_t cycles(void) { return 0; }

/* Native oracle for testing the firmware packing and graph without MAGIA. */
#ifndef HAQ_MIXED
static void launch(uint16_t *a, uint16_t *b, int16_t *c,
                   unsigned m, unsigned k, unsigned n, unsigned index)
{
    (void)index;
    for (unsigned row = 0; row < m; ++row)
        for (unsigned col = 0; col < n; ++col) {
            int sum = 0;
            for (unsigned word = 0; word < k; ++word) {
                unsigned weight = a[row * k + word], activation = b[word * n + col];
                for (unsigned shift = 0; shift < 16; shift += 4) {
                    int signed_weight = (weight >> shift) & 15;
                    if (signed_weight >= 8)
                        signed_weight -= 16;
                    sum += signed_weight * (int)((activation >> shift) & 15);
                }
            }
            c[row * n + col] = (int16_t)sum;
        }
}
#endif
#endif

#ifdef HAQ_MIXED
#include "haq_mac.h"
#else

static unsigned smoke_code(unsigned word, unsigned col, unsigned lane)
{
    return (word + 3 * col + (1u << lane)) & 15u;
}

static int accelerator_check(void)
{
    enum { rows = 16, length = 16, cols = 16 };
    uint16_t *a = scratch_base();
    uint16_t *b = a + rows * length;
    int16_t *c = (int16_t *)(b + length * cols);
    memset(a, 0, rows * length * sizeof(*a));
    memset(c, 0, rows * cols * sizeof(*c));
    for (unsigned row = 0; row < rows; ++row) {
        a[row * length + row] = 0x87f1u;
        a[row * length + (row + 1) % length] = 0x0100u;
    }
    for (unsigned word = 0; word < length; ++word)
        for (unsigned col = 0; col < cols; ++col) {
            uint16_t value = 0;
            for (unsigned lane = 0; lane < 4; ++lane)
                value |= smoke_code(word, col, lane) << (lane * 4);
            b[word * cols + col] = value;
        }
    launch(a, b, c, rows, length, cols, 0);
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned col = 0; col < cols; ++col) {
            int expected = (int)smoke_code(row, col, 0) - (int)smoke_code(row, col, 1) +
                           7 * (int)smoke_code(row, col, 2) - 8 * (int)smoke_code(row, col, 3) +
                           (int)smoke_code((row + 1) % length, col, 2);
            if (c[row * cols + col] != expected) {
                printf("JACK_SMOKE hart=%u row=%u col=%u got=%d expected=%d status=FAIL\n",
                       hart_id(), row, col, c[row * cols + col], expected);
                return 1;
            }
        }
    printf("JACK_SMOKE hart=%u M=16 Kwords=16 N=16 status=PASS\n", hart_id());
    return 0;
}

/* Cutoffs encode the exact binary32 divide and round-to-nearest-even decision. */
static uint8_t quantize(float value, const uint32_t *cutoffs)
{
    union { float value; uint32_t bits; } input = {.value = value};
    if (input.bits & UINT32_C(0x80000000))
        return 0;
    unsigned bin = 8 * (input.bits >= cutoffs[7]);
    bin += 4 * (input.bits >= cutoffs[bin + 3]);
    bin += 2 * (input.bits >= cutoffs[bin + 1]);
    return bin + (input.bits >= cutoffs[bin]);
}

static void initialize_activations(const mac_layer_t *layer, const float *input,
                                   uint8_t *codes, unsigned row_start, unsigned row_end)
{
    int top = (int)(row_start * layer->stride_height) - (int)layer->pad_top;
    int bottom = (int)((row_end - 1) * layer->stride_height + layer->kernel_height) -
                 (int)layer->pad_top;
    unsigned first = top > 0 ? (unsigned)top : 0;
    unsigned last = bottom < (int)layer->input_height ? (unsigned)bottom : layer->input_height;
    const unsigned padded_height = layer->input_height + 2;
    const unsigned padded_width = layer->input_width + 2;
    uint32_t cutoffs[15];
    memcpy(cutoffs, layer->activation_cutoffs, sizeof(cutoffs));
    memset(codes, 0, (layer->input_channels * padded_height + 1) * padded_width);
    for (unsigned channel = 0; channel < layer->input_channels; ++channel)
        for (unsigned row = first; row < last; ++row) {
            const float *values = input + (channel * layer->input_height + row) * layer->input_width;
            uint8_t *row_codes = codes + (channel * padded_height + row + layer->pad_top) *
                                         padded_width + layer->pad_left;
            for (unsigned col = 0; col < layer->input_width; ++col)
                row_codes[col] = quantize(values[col], cutoffs);
        }
}

static void pack_columns(const mac_layer_t *layer, const uint8_t *codes, uint16_t *out,
                         unsigned row_start, unsigned row_end, unsigned padded_cols)
{
    const unsigned kernel_size = layer->kernel_height * layer->kernel_width;
    const unsigned depth = layer->input_channels * kernel_size;
    const unsigned words = (depth + 3) / 4;
    const unsigned width = layer->input_width + 2;
    const unsigned plane_size = (layer->input_height + 2) * width;
    const uint8_t *zeros = codes + layer->input_channels * plane_size;
    const unsigned col_end = layer->output_width * layer->stride_width;
    memset(out + words * padded_cols, 0,
           (layer->packed_width - words) * padded_cols * sizeof(*out));
    for (unsigned word = 0; word < words; ++word) {
        uint16_t *packed = out + word * padded_cols;
        const uint8_t *bases[4] = {0};
        unsigned lanes = depth - word * 4;
        if (lanes > 4)
            lanes = 4;
        for (unsigned lane = 0; lane < lanes; ++lane) {
            unsigned k = word * 4 + lane;
            unsigned spatial = k % kernel_size;
            bases[lane] = codes + (k / kernel_size) * plane_size +
                          (spatial / layer->kernel_width) * width + spatial % layer->kernel_width;
        }
        for (unsigned y = row_start; y < row_end; ++y) {
            const unsigned offset = y * layer->stride_height * width;
            const uint8_t *r0 = bases[0] + offset;
            const uint8_t *r1 = bases[1] ? bases[1] + offset : zeros;
            const uint8_t *r2 = bases[2] ? bases[2] + offset : zeros;
            const uint8_t *r3 = bases[3] ? bases[3] + offset : zeros;
            for (unsigned x = 0; x < col_end; x += layer->stride_width)
                *packed++ = r0[x] | (r1[x] << 4) | (r2[x] << 8) | (r3[x] << 12);
        }
        const unsigned cols = (row_end - row_start) * layer->output_width;
        if (cols != padded_cols)
            memset(packed, 0, (padded_cols - cols) * sizeof(*packed));
    }
}

static int diagnostics;

static void mac(const mac_layer_t *layer, const float *input, float *output)
{
    const unsigned hart = hart_id();
    const unsigned row_start = hart * layer->output_height / NUM_HARTS;
    const unsigned row_end = (hart + 1) * layer->output_height / NUM_HARTS;
    const unsigned cols = (row_end - row_start) * layer->output_width;
    if (cols) {
        layer_stats_t *record = &stats[hart][layer->index];
        const unsigned padded_cols = (cols + 15) & ~15u;
        const unsigned a_count = layer->padded_rows * layer->packed_width;
        const unsigned b_count = layer->packed_width * padded_cols;
        const unsigned c_count = layer->padded_rows * padded_cols;
        uint16_t *a = scratch_base();
        uint16_t *b = a + a_count;
        int16_t *c = (int16_t *)(b + b_count);
        uint8_t *codes = (uint8_t *)(c + c_count);
        uint32_t start = diagnostics ? cycles() : 0;
        memcpy(a, layer->weights, a_count * sizeof(*a));
        memset(c, 0, c_count * sizeof(*c));
        initialize_activations(layer, input, codes, row_start, row_end);
        pack_columns(layer, codes, b, row_start, row_end, padded_cols);
        uint32_t ready = diagnostics ? cycles() : 0;
        launch(a, b, c, layer->padded_rows, layer->packed_width, padded_cols, layer->index);
        uint32_t done = diagnostics ? cycles() : 0;
        for (unsigned channel = 0; channel < layer->output_channels; ++channel) {
            float *dst = output + (channel * layer->output_height + row_start) * layer->output_width;
            const int16_t *src = c + channel * padded_cols;
            const float scale = layer->scales[channel];
            const float bias = layer->bias[channel];
            const float correction = layer->correction[channel];
            for (unsigned col = 0; col < cols; ++col) {
                float scaled = (float)src[col] * scale;
                dst[col] = (scaled + bias) + correction;
            }
        }
        if (diagnostics) {
            record->pack = ready - start;
            record->redmule = done - ready;
            record->post = cycles() - done;
            if (NUM_HARTS == 1 || NUM_HARTS == 4) {
                unsigned expected_start = NUM_HARTS == 4 ? (hart + 1) * layer->output_channels : 0;
                for (unsigned channel = 0; channel < layer->output_channels; ++channel) {
                    uint32_t hash = UINT32_C(2166136261);
                    for (unsigned col = 0; col < cols; ++col)
                        hash = (hash ^ (uint16_t)c[channel * padded_cols + col]) * UINT32_C(16777619);
                    record->checks_failed += hash != layer->expected_accum[expected_start + channel];
                }
            }
            printf("JACK_LAYER hart=%u node=%u pack=%u redmule=%u post=%u bad=%u\n", hart,
                   layer->index, record->pack, record->redmule, record->post, record->checks_failed);
        }
    }
    sync_tiles();
}

#endif

/* On this MAGIA build (CV32E40P, FPU with Zfinx) fsub.s returns 0x80800001
 * for every operand pair, while fadd.s, fmul.s and fsgnjn.s are correct
 * (RTL self-test, 2026-11-30). IEEE 754 defines a - b as a + (-b), so negate
 * b in the integer register and add. The empty asm hides the negation from
 * GCC, which would otherwise fold a + (-b) back into fsub.s. */
static inline float sub_f32(float a, float b)
{
#if defined(__riscv) && defined(JACK_ZFINX)
    union { float value; uint32_t raw; } negated = {.value = b};
    negated.raw ^= UINT32_C(0x80000000);
    asm volatile("" : "+r"(negated.raw));
    return a + negated.value;
#else
    return a - b;
#endif
}

static float divide(float numerator, float denominator)
{
#ifdef JACK_ZFINX
    /* This MAGIA configuration enables FP add/mul but omits the divider. */
    extern float __divsf3(float, float);
    return __divsf3(numerator, denominator);
#else
    return numerator / denominator;
#endif
}

#if defined(JACK_DIAGNOSTICS) && defined(HAQ_MIXED)
/* Hash each tile's share (contiguous quarter of a tensor), the same way on
 * MAGIA (one share per hart) and natively (all four shares in turn). */
static unsigned tensor_seq;
static void tensor_hash(const char *what, const float *t, unsigned count)
{
#ifdef __riscv
    unsigned part = hart_id(), parts_end = part + 1;
#else
    unsigned part = 0, parts_end = HAQ_HARTS;
#endif
    for (; part < parts_end; ++part) {
        uint32_t h = UINT32_C(2166136261);
        for (unsigned i = part * count / HAQ_HARTS; i < (part + 1) * count / HAQ_HARTS; ++i) {
            union { float value; uint32_t raw; } v = {.value = t[i]};
            h = (h ^ v.raw) * UINT32_C(16777619);
        }
        union { float value; uint32_t raw; } v0 = {.value = t[part * count / HAQ_HARTS]},
                                             v1 = {.value = t[part * count / HAQ_HARTS + 1]};
        printf("HAQ_TENSOR seq=%u %s part=%u hash=%x first=%x,%x\n", tensor_seq, what, part, h,
               v0.raw, v1.raw);
    }
}
#define TENSOR_HASH(what, t, count) tensor_hash(what, t, count)
#define TENSOR_NEXT() (++tensor_seq)
#else
#define TENSOR_HASH(what, t, count) ((void)0)
#define TENSOR_NEXT() ((void)0)
#endif

static void batchnorm(const float *input, float *output, unsigned channels, unsigned pixels,
                      const float *gamma, const float *beta, const float *mean, const float *inv_denom)
{
    TENSOR_HASH("bn_in", input, channels * pixels);
    const unsigned hart = hart_id();
#if defined(JACK_DIAGNOSTICS) && defined(HAQ_MIXED)
    {
#ifdef __riscv
        unsigned part = hart, parts_end = hart + 1;
#else
        unsigned part = 0, parts_end = HAQ_HARTS;
#endif
        for (; part < parts_end; ++part) {
            unsigned c = part * channels / HAQ_HARTS;
            union { float value; uint32_t raw; } g = {.value = gamma[c]}, b = {.value = beta[c]},
                m = {.value = mean[c]}, d = {.value = inv_denom[c]};
            printf("HAQ_BNPARAM seq=%u part=%u gamma=%x beta=%x mean=%x inv=%x\n", tensor_seq, part,
                   g.raw, b.raw, m.raw, d.raw);
        }
    }
#endif
    for (unsigned channel = hart * channels / NUM_HARTS;
         channel < (hart + 1) * channels / NUM_HARTS; ++channel) {
        const float center = mean[channel];
        const float multiplier = gamma[channel];
        const float inverse = inv_denom[channel];
        const float offset = beta[channel];
        for (unsigned p = channel * pixels; p < (channel + 1) * pixels; ++p)
            output[p] = (multiplier * sub_f32(input[p], center)) * inverse + offset;
    }
    TENSOR_HASH("bn_out", output, channels * pixels);
    TENSOR_NEXT();
    sync_tiles();
}

static void relu(const float *input, float *output, unsigned count)
{
    TENSOR_HASH("relu_in", input, count);
    const unsigned hart = hart_id();
    for (unsigned i = hart * count / NUM_HARTS; i < (hart + 1) * count / NUM_HARTS; ++i)
        output[i] = input[i] > 0.0f ? input[i] : 0.0f;
    TENSOR_HASH("relu_out", output, count);
    TENSOR_NEXT();
    sync_tiles();
}

static void add(const float *left, const float *right, float *output, unsigned count)
{
    const unsigned hart = hart_id();
    for (unsigned i = hart * count / NUM_HARTS; i < (hart + 1) * count / NUM_HARTS; ++i)
        output[i] = left[i] + right[i];
    sync_tiles();
}

static float nearby_sum(const float *values, unsigned count)
{
    /* The contiguous length-64 NumPy reduction has eight independent accumulators. */
    float lanes[8] = {0};
    for (unsigned i = 0; i < count; i += 8)
        for (unsigned lane = 0; lane < 8; ++lane)
            lanes[lane] += values[i + lane];
    return ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
           ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
}

static void average_pool(const float *input, float *output, unsigned channels, unsigned pixels)
{
    const unsigned hart = hart_id();
    for (unsigned c = hart * channels / NUM_HARTS; c < (hart + 1) * channels / NUM_HARTS; ++c)
        output[c] = nearby_sum(input + c * pixels, pixels) * 0.015625f;
    sync_tiles();
}

static void softmax(const float *input, float *output, unsigned count)
{
    if (hart_id() == 0) {
        float maximum = input[0];
        for (unsigned i = 1; i < count; ++i)
            if (input[i] > maximum)
                maximum = input[i];
        float denom = 0;
        for (unsigned i = 0; i < count; ++i) {
            output[i] = expf(sub_f32(input[i], maximum));
            denom += output[i];
        }
        for (unsigned i = 0; i < count; ++i)
            output[i] = divide(output[i], denom);
    }
    sync_tiles();
}

#include "resnet8_fixture.h"

int main(void)
{
#ifdef __riscv
    eu_init();
    if (fsync_init() != 0)
        fail("fsync_init", 0);
    eu_fsync_init(0);
    eu_redmule_init(0);
    if (redmule_init() != 0)
        fail("redmule_init", 0);
    perf_init();
#else
    diagnostics = 1;
#endif
#ifdef JACK_DIAGNOSTICS
    diagnostics = 1;
#endif
    unsigned tile = hart_id();
    if (tile == 0)
        printf("JACK_BEGIN sample=%d label=%d tiles=%u diagnostic=%d\n",
               sample_index, sample_label, NUM_HARTS, diagnostics);
#ifdef JACK_ZFINX
    volatile float operand = 2.5f;
    if (operand * operand + operand != 8.75f)
        fail("zfinx_smoke", 0);
#endif
    if (accelerator_check()) {
#ifdef __riscv
        fail("packed_gemm_smoke", 0);
#else
        return 1;
#endif
    }
#ifdef HAQ_SELFTEST
    if (tile == 0) {
        /* FP32 check with the first BatchNorm's real operands. */
        union bits { float value; uint32_t raw; };
        static union bits in[4] = {{.raw = 0xc35f0b3du}, {.raw = 0xc3643cc4u},
                                   {.raw = 0xbfd64298u}, {.raw = 0x4257fa80u}};
        static union bits out[4];
        volatile union bits g = {.raw = 0x3c3b6000u}, b = {.raw = 0x3e3b6000u},
                            mz = {.raw = 0}, one = {.raw = 0x3f800000u};
        const float center = mz.value, multiplier = g.value, inverse = one.value, offset = b.value;
        union bits s = {.value = in[0].value - center};
        union bits p = {.value = s.value * multiplier};
        union bits q = {.value = p.value * inverse};
        union bits r = {.value = q.value + offset};
        printf("HAQ_FP step sub=%x mul=%x mul=%x add=%x\n", s.raw, p.raw, q.raw, r.raw);
        for (unsigned i = 0; i < 4; ++i)
            out[i].value = (multiplier * (in[i].value - center)) * inverse + offset;
        printf("HAQ_FP loop %x %x %x %x\n", out[0].raw, out[1].raw, out[2].raw, out[3].raw);
        union bits t = {.value = in[0].value * multiplier};
        union bits u = {.value = (in[0].value - 1.0f) * multiplier};
        printf("HAQ_FP mulonly=%x subconst=%x\n", t.raw, u.raw);
#ifdef __riscv
        {
            volatile uint32_t vx = 0xc35f0b3du, vy = 0x3fc00000u, vz = 0, vnz = 0x80000000u,
                              vny = 0xbfc00000u;
            uint32_t x = vx, y = vy, z = vz, nz = vnz, ny = vny, r[8];
            asm volatile("fsub.s %0, %1, %2" : "=r"(r[0]) : "r"(x), "r"(y));
            asm volatile("fadd.s %0, %1, %2" : "=r"(r[1]) : "r"(x), "r"(z));
            asm volatile("fadd.s %0, %1, %2" : "=r"(r[2]) : "r"(x), "r"(nz));
            asm volatile("fadd.s %0, %1, %2" : "=r"(r[3]) : "r"(x), "r"(ny));
            asm volatile("fsub.s %0, %1, %2" : "=r"(r[4]) : "r"(z), "r"(x));
            asm volatile("fmul.s %0, %1, %2" : "=r"(r[5]) : "r"(x), "r"(z));
            asm volatile("fsgnjn.s %0, %1, %1" : "=r"(r[6]) : "r"(y));
            asm volatile("fsub.s %0, %1, %2" : "=r"(r[7]) : "r"(x), "r"(z));
            printf("HAQ_FP asm sub_xy=%x add_x0=%x add_xn0=%x add_xny=%x sub_0x=%x mul_x0=%x neg_y=%x sub_x0=%x\n",
                   r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        }
#endif
        fp16_sweep();   /* checked offline against fp16_model.py selftest */
        unsigned bad = haq_sweep();
        printf("JACK_RESULT predicted=0 expected=0 mismatches=%u status=%s\n", bad, bad ? "FAIL" : "PASS");
    }
    sync_tiles();
    return 0;
#endif
    const unsigned count = sizeof(network_input) / sizeof(*network_input);
    for (unsigned i = tile * count / NUM_HARTS; i < (tile + 1) * count / NUM_HARTS; ++i)
        network_input[i] = fixture_input[i];
    sync_tiles();
    uint32_t begin = cycles();
#ifdef __riscv
    if (tile == 0) {
        clock_marker(1);
        asm volatile("addi x0, x0, 0x5AA" ::: "memory");
    }
#endif
    run_network();
#ifdef __riscv
    if (tile == 0) {
        asm volatile("addi x0, x0, 0x5FF" ::: "memory");
        clock_marker(2);
    }
#endif
    uint32_t elapsed = cycles() - begin;
    printf("JACK_CYCLES hart=%u cycles=%u\n", tile, elapsed);
#ifdef HAQ_MIXED
    haq_report(tile);
#endif
    if (tile == 0) {
        unsigned prediction = 0, expected_prediction = 0, mismatches = 0;
        for (unsigned i = 0; i < sizeof(NETWORK_SCORES) / sizeof(*NETWORK_SCORES); ++i) {
            union { uint32_t bits; float value; } score = {.value = NETWORK_SCORES[i]};
            printf("JACK_SCORE class=%u fp32=%08x\n", i, score.bits);
            float error = sub_f32(score.value, expected_scores[i]);
            if (!(error >= -0.000005f && error <= 0.000005f))
                ++mismatches;
            if (score.value > NETWORK_SCORES[prediction])
                prediction = i;
            if (expected_scores[i] > expected_scores[expected_prediction])
                expected_prediction = i;
        }
        for (unsigned h = 0; h < NUM_HARTS; ++h)
            for (unsigned i = 0; i < 30; ++i)
                mismatches += stats[h][i].checks_failed;
        network_status = mismatches || prediction != expected_prediction;
        printf("JACK_RESULT predicted=%u expected=%u mismatches=%u status=%s\n", prediction,
               expected_prediction, mismatches, network_status ? "FAIL" : "PASS");
    }
    sync_tiles();
    return network_status;
}

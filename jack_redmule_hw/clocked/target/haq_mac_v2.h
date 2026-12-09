/* Per-job W4A4/W8A8 on a RedMulE with the mixed configuration extension.
 * Included in main.c to share the SDK startup, graph and tile barriers. */
#ifdef __riscv
#include "utils/redmule_isa_utils.h"
#endif

static int diagnostics;

static void haq_launch(unsigned bits, uint16_t *weights, uint16_t *inputs, int16_t *out,
                       unsigned m, unsigned k, unsigned n)
{
#ifdef __riscv
    const uint32_t mode = bits == 4 ? 1u : 2u;
    asm volatile("fence rw, rw" ::: "memory");
    while ((int32_t)HWPE_READ(REDMULE_ACQUIRE) < 0) {}
    HWPE_WRITE((n << 16) | m, REDMULE_MCFG0_PTR);
    HWPE_WRITE((mode << 27) | (1u << 25) | (1u << 23) | (1u << 20) | k,
               REDMULE_MCFG1_PTR);
    HWPE_WRITE(0, REDMULE_MCFG2_PTR);
    redmule_mm_marith((uintptr_t)out, (uintptr_t)inputs, (uintptr_t)weights);
    redmule_mm_commit_trigger();
    if (!eu_redmule_wait(WFE))
        fail("mixed_gemm_wait", bits);
    asm volatile("fence rw, rw" ::: "memory");
#else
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
            if (sum < INT16_MIN || sum > INT16_MAX) abort();
            out[r*n+c] = (int16_t)sum;
        }
#endif
}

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

/* One hart's share of a MAC node: output rows [row_start, row_end).
 * Each input value in the hart's receptive field is quantized once into a
 * zero-padded code plane. The RedMulE operands are then packed from that plane
 * through precomputed offsets, so the per-element loops have no division and
 * no quantization. Returns the number of channel hashes that differ from the
 * Python model. */
static unsigned mac_part(const mac_layer_t *l, const float *input, float *output, unsigned hart)
{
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
    uint16_t *w = (uint16_t *)(where + HAQ_BLOCK);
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
                         ? haq_code(src[x], bits, l->activation_cutoffs) : 0;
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
                memset(c, 0, cells*sizeof(*c));
                haq_launch(bits, w, a, c, l->padded_rows, k, n);
                for (unsigned i = 0; i < cells; ++i) sums[i] += (int32_t)c[i] * (1 << shift);
            }
            begin = stop;
        }
        for (unsigned ch = 0; ch < l->output_channels; ++ch)
            for (unsigned pos = 0; pos < count; ++pos) {
                int32_t sum = sums[ch*n+pos];
                hash[ch] = (hash[ch] ^ (uint32_t)sum) * UINT32_C(16777619);
                output[ch*image_area+start+pos] = ((float)sum*l->scales[ch]+l->bias[ch])+l->correction[ch];
            }
    }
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
}

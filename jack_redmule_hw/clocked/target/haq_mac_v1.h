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

static void mac(const mac_layer_t *l, const float *input, float *output)
{
    const uint32_t layer_start = cycles();
    const unsigned hart = hart_id(), bits = l->bits, lanes = 16 / bits;
    const unsigned first = hart * l->output_height / NUM_HARTS * l->output_width;
    const unsigned end = (hart+1) * l->output_height / NUM_HARTS * l->output_width;
    const unsigned depth = l->input_channels * l->kernel_height * l->kernel_width;
    const unsigned image_area = l->output_height * l->output_width;
    const unsigned plane_mask = (1u << l->plane_bits) - 1;
    uint32_t hash[64];
    for (unsigned ch = 0; ch < l->output_channels; ++ch) hash[ch] = UINT32_C(2166136261);

    /* Stream bounded spatial blocks. The emitter checks the scratch layout
     * and the absolute contribution of each positive/negative weight group. */
    for (unsigned start = first; start < end; start += 64) {
        unsigned count = end-start < 64 ? end-start : 64;
        unsigned n = (count + 15u) & ~15u;
        unsigned cells = n * l->padded_rows;
        int32_t *sums = (int32_t *)scratch_base();
        uint8_t *cols = (uint8_t *)(sums + cells);
        uint16_t *w = (uint16_t *)(cols + depth*n);
        memset(sums, 0, cells * sizeof(*sums));
        memset(cols, 0, depth*n);
        for (unsigned d = 0; d < depth; ++d) {
            unsigned kw = d % l->kernel_width;
            unsigned kh = d / l->kernel_width % l->kernel_height;
            unsigned channel = d / (l->kernel_width * l->kernel_height);
            for (unsigned pos = 0; pos < count; ++pos) {
                unsigned flat = start + pos;
                int y = (int)(flat / l->output_width * l->stride_height + kh) - (int)l->pad_top;
                int x = (int)(flat % l->output_width * l->stride_width + kw) - (int)l->pad_left;
                if (y >= 0 && x >= 0 && (unsigned)y < l->input_height && (unsigned)x < l->input_width)
                    cols[d*n+pos] = haq_code(input[(channel*l->input_height+y)*l->input_width+x],
                                             bits, l->activation_cutoffs);
            }
        }
        unsigned begin = 0;
        for (unsigned group = 0; group < l->chunks; ++group) {
            unsigned stop = l->ends[group], words = stop-begin, k = (words+15u) & ~15u;
            uint16_t *a = w + l->padded_rows*k;
            int16_t *c = (int16_t *)(a + k*n);
            memset(w, 0, l->padded_rows*k*sizeof(*w));
            for (unsigned ch = 0; ch < l->output_channels; ++ch)
                memcpy(w+ch*k, l->weights+ch*l->packed_width+begin, words*sizeof(*w));
            for (unsigned plane = 0; plane < bits; plane += l->plane_bits) {
                memset(a, 0, k*n*sizeof(*a));
                for (unsigned j = 0; j < words; ++j)
                    for (unsigned lane = 0; lane < lanes; ++lane) {
                        unsigned d = (begin+j)*lanes+lane;
                        if (d >= depth) break;
                        for (unsigned pos = 0; pos < count; ++pos)
                            a[j*n+pos] |= ((cols[d*n+pos] >> plane) & plane_mask) << (lane*bits);
                    }
                memset(c, 0, cells*sizeof(*c));
                haq_launch(bits, w, a, c, l->padded_rows, k, n);
                for (unsigned i = 0; i < cells; ++i) sums[i] += (int32_t)c[i] * (1 << plane);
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
    if (end > first) {
        unsigned offset = NUM_HARTS == 4 ? (hart+1)*l->output_channels : 0;
        for (unsigned ch = 0; ch < l->output_channels; ++ch)
            stats[hart][l->index].checks_failed += hash[ch] != l->expected_accum[offset+ch];
    }
    stats[hart][l->index].redmule = cycles() - layer_start;
    sync_tiles();
    stats[hart][l->index].post = cycles() - layer_start;
    haq_layer_bits[l->index] = (unsigned char)bits;
}

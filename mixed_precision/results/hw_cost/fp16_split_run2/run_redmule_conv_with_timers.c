static int run_redmule_conv(volatile conv2dgemm_fp16_spatz_params_t *params)
{
    uint32_t _sp_t0 = perf_get_cycles();
    /* This Spatz stage packs B and initializes the in-place addend Y to zero. */
    int ret = offload_spatz_task((void *)params);
    uint32_t _sp_t1 = perf_get_cycles();
    if (ret)
        return ret;
    ret = redmule_init();
    if (ret)
        return ret;
    eu_redmule_init(0);
    asm volatile("fence rw, rw" ::: "memory");

    /* HAL dimensions: output rows, reduction length, output columns. */
    ret = redmule_gemm((uint32_t)params->redmule_A, (uint32_t)params->shard_B,
                       (uint32_t)params->shard_Y, (uint16_t)params->M,
                       (uint16_t)params->redmule_k, (uint16_t)params->N);
    if (ret)
        return ret;
    if (!eu_redmule_wait(WFE))
        return EIO;

    uint32_t _sp_t2 = perf_get_cycles();
    params->stage = CONV2DGEMM_ADD_BIAS;
    asm volatile("fence rw, rw" ::: "memory");
    ret = offload_spatz_task((void *)params);
    uint32_t _sp_t3 = perf_get_cycles();
    printf("[SPLIT] tile=%u M=%u K=%u N=%u pack=%u gemm=%u bias=%u\n", (unsigned)HID,
           (unsigned)params->M, (unsigned)params->redmule_k, (unsigned)params->N,
           _sp_t1 - _sp_t0, _sp_t2 - _sp_t1, _sp_t3 - _sp_t2);
    return ret;
}

static int init_input_params(void *params, const float16 *X, const float16 *W, const float16 *B)
{
    volatile conv2dgemm_fp16_spatz_params_t *conv_params;
    uint32_t oc_start;
    uint32_t K_g;
    uint32_t M;
    uint32_t N;
    uint32_t total_in;

    conv_params = (volatile conv2dgemm_fp16_spatz_params_t *)params;
    K_g         = conv_params->K / conv_params->group; /* compact weights per output channel */
    oc_start    = conv_params->oc_start;
    M           = conv_params->M;
    N           = conv_params->N;
    total_in = conv_params->n_batches * conv_params->c_in * conv_params->h_in * conv_params->w_in;

    /* GEMM does Y = alpha * A @ B + beta * C; beta gates the bias term. */
    mmio_fp16(conv_params->alpha) = (float16)1.0f;
    mmio_fp16(conv_params->beta)  = conv_params->has_bias ? (float16)1.0f : (float16)0.0f;

    uint32_t _si_t0 = perf_get_cycles();
    /* The whole input, contiguous in L2 -> a straight 1D transfer */
    idma_memcpy_1d(0, (uint32_t)X, (uint32_t)conv_params->shard_X, total_in * sizeof(float16));
    eu_idma_wait_a2o(WFE);
    uint32_t _si_t1 = perf_get_cycles(), _si_t2 = _si_t1;

    if (M > 0) {
        /* Weights A = [M, K_g] are each output channel's compact weights, contiguous in W
           (which is [C_out, K_g]); this tile's rows W[oc_start : oc_start+M] are a plain 1D DMA.
           The grouped GEMM applies each row to its own group block of B (see the Spatz task). */
        idma_memcpy_1d(0,
                       (uint32_t)(W + oc_start * K_g),
                       (uint32_t)conv_params->shard_A,
                       M * K_g * sizeof(float16));
        eu_idma_wait_a2o(WFE);
        _si_t2 = perf_get_cycles();

        /* Bias: broadcast the per-output-channel value over the N columns of C (a
           broadcast, not a plain copy -> scalar). */
        if (conv_params->has_bias) {
            for (uint32_t m = 0; m < M; m++) {
                float16 b = B[oc_start + m];
                for (uint32_t n = 0; n < N; n++)
                    mmio_fp16(conv_params->shard_C + (m * N + n) * sizeof(float16)) = b;
            }
        }
    }

    uint32_t _si_t3 = perf_get_cycles();
    printf("[SPLITIN] tile=%u M=%u N=%u xbytes=%u wbytes=%u x_dma=%u w_dma=%u bias_bcast=%u\n",
           (unsigned)HID, (unsigned)M, (unsigned)N, (unsigned)(total_in * sizeof(float16)),
           (unsigned)(M * K_g * sizeof(float16)), _si_t1 - _si_t0, _si_t2 - _si_t1, _si_t3 - _si_t2);
    return 0;
}


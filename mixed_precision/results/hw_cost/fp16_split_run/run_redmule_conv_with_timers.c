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


// Per-tile RedMulE GEMM latency of ResNet-8's convolutions on the clocked MAGIA RTL with
// the dual-path RedMulE (dual_path_redmule_2026-12-08). Adapted from test_jack_gemm of
// hw/gvsoc_patch/0002 (Huihang Li): the cases and golden data are the same
// (hw/gvsoc_port/gen_layer_test.py), but every tile runs every case from its own L1 at
// the same time, as the four tiles do in the network, and checks every output bit for bit.
//
// Cycles: the simulator's REDMULE_JOB lines (install_redmule_monitor.py) count the cycles
// with RedMulE busy, as RedMulE's own testbench does ("hwpe cycles"); this program also
// prints the control core's cycles from the trigger write to the end-of-job event.
//
// Register use (patched RedMulE, redmule_regif.rdl): mcnfig1 = n | GEMM << 20 |
// Float16 in << 23 | Float16 out << 25 | jack_fmt << 27 | x_signed << 30 |
// w_signed << 31; mcnfig3 = jack_shift << 16. n counts 16-bit elements.

#include <stdint.h>
#include "test.h"

#include "tile.h"
#include "fsync.h"
#include "idma.h"
#include "redmule.h"
#include "eventunit.h"
#include "utils/redmule_isa_utils.h"

#define WAIT_MODE         WFE
#define REDMULE_MCFG3_PTR 0x3C
#define SCRATCH_OFFSET    0x20000u   /* stacks sit in [0x10000, 0x1C000) of each L1 */

static uint32_t jack_gemm(uint32_t x, uint32_t w, uint32_t y, const jack_case_t *c)
{
    uint32_t mcfg0 = ((uint32_t)c->k << 16) | c->m;
    uint32_t mcfg1 = (0x1u << 25) | (0x1u << 23) | (0x1u << 20) | c->n | ((uint32_t)c->fmt << 27) |
                     ((uint32_t)c->xs << 30) | ((uint32_t)c->ws << 31);
    asm volatile("fence rw, rw" ::: "memory");
    while ((int32_t)HWPE_READ(REDMULE_ACQUIRE) < 0) {}
    HWPE_WRITE(mcfg0, REDMULE_REG_OFFS + REDMULE_MCFG0_PTR);
    HWPE_WRITE(mcfg1, REDMULE_REG_OFFS + REDMULE_MCFG1_PTR);
    HWPE_WRITE(0, REDMULE_REG_OFFS + REDMULE_MCFG2_PTR);
    HWPE_WRITE((uint32_t)c->shift << 16, REDMULE_REG_OFFS + REDMULE_MCFG3_PTR);
    HWPE_WRITE(x, REDMULE_REG_OFFS + REDMULE_REG_X_PTR);
    HWPE_WRITE(w, REDMULE_REG_OFFS + REDMULE_REG_W_PTR);
    HWPE_WRITE(y, REDMULE_REG_OFFS + REDMULE_REG_Z_PTR);
    HWPE_WRITE((0b001 << 10) | (0b001 << 7), REDMULE_REG_OFFS + REDMULE_ARITH_PTR);
    uint32_t start = perf_get_cycles();
    HWPE_WRITE(0, REDMULE_TRIGGER); /* commit and start */
    eu_redmule_wait(WAIT_MODE);
    uint32_t cycles = perf_get_cycles() - start;
    asm volatile("fence rw, rw" ::: "memory");
    return cycles;
}

static uint32_t align32(uint32_t a) { return (a + 31u) & ~31u; }

int main(void)
{
    uint32_t hartid = get_hartid();

    fsync_init();
    idma_init();
    redmule_init();
#if STALLING == 0
    eu_init();
    eu_fsync_init(0);
    eu_redmule_init(0);
    eu_idma_init(0);
#endif

    uint32_t errors = 0;
    uint32_t l1 = get_l1_base(hartid) + SCRATCH_OFFSET;
    for (uint32_t c = 0; c < JACK_N_CASES; c++) {
        const jack_case_t *t = &jack_cases[c];
        uint32_t xb = (uint32_t)t->m * t->n * 2, wb = (uint32_t)t->n * t->k * 2;
        uint32_t yb = (uint32_t)t->m * t->k * 2;
        uint32_t lx = l1, lw = align32(lx + xb), ly = align32(lw + wb);

        idma_memcpy_1d(0, (uint32_t)t->x, lx, xb);
        eu_idma_wait_a2o(WAIT_MODE);
        idma_memcpy_1d(0, (uint32_t)t->w, lw, wb);
        eu_idma_wait_a2o(WAIT_MODE);
        idma_memcpy_1d(0, (uint32_t)t->y, ly, yb);
        eu_idma_wait_a2o(WAIT_MODE);

        /* All tiles start each job together, as in the network. */
        fsync_sync_level(MAX_SYNC_LVL - 1, 0);
#if STALLING == 0
        eu_fsync_wait(WAIT_MODE);
#endif
        uint32_t cycles = jack_gemm(lx, lw, ly, t);

        uint32_t bad = 0;
        for (uint32_t i = 0; i < (uint32_t)t->m * t->k; i++) {
            uint16_t got = *(volatile uint16_t *)(ly + 2 * i);
            if (got != t->z[i]) {
                if (bad < 3)
                    printf("  tile %d %s: output %d is 0x%x, expected 0x%x\n", hartid, t->name, i,
                           got, t->z[i]);
                bad++;
            }
        }
        printf("JACK_GEMM tile=%d case=%d core_cycles=%d bad=%d outputs=%d name=%s\n", hartid, c,
               cycles, bad, t->m * t->k, t->name);
        errors += bad;
    }
    printf("JACK_GEMM_DONE tile=%d errors=%d\n", hartid, errors);

    fsync_sync_level(MAX_SYNC_LVL - 1, 0);
#if STALLING == 0
    eu_fsync_wait(WAIT_MODE);
#endif
    return errors;
}

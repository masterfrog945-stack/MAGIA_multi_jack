// Replays gen_port_vectors.py vectors through the Jack-style unit's GVSoC port.
// jack_port.inc is cut out of light_redmule_v2.cpp by check_port.sh, so this tests the
// code GVSoC actually compiles.
#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr uint32_t JACK_OFF  = 0;
static constexpr uint32_t JACK_E4M3 = 1;
static constexpr uint32_t JACK_E5M2 = 2;
static constexpr uint32_t JACK_INT8 = 3;
static constexpr uint32_t JACK_INT4 = 4;

#include "jack_port.inc"

int main(int argc, char **argv)
{
    FILE *f = fopen(argc > 1 ? argv[1] : "port_vectors.txt", "r");
    if (!f) { perror("vectors"); return 2; }
    char kind[16];
    unsigned fmt, xs, ws, x, w, acc, exp;
    long n[5] = {0}, bad[5] = {0}, nreq = 0, badreq = 0;
    while (fscanf(f, "%15s %u %u %u %x %x %x %x", kind, &fmt, &xs, &ws, &x, &w, &acc, &exp) == 8) {
        if (strcmp(kind, "requant") == 0) {
            uint16_t got = jack_requant((int32_t)acc, x);
            nreq++;
            if (got != (uint16_t)exp && badreq++ < 5)
                printf("requant shift %u acc %08x: got %04x expected %04x\n", x, acc, got, exp);
            continue;
        }
        uint32_t got;
        if (fmt <= JACK_E5M2)
            got = jack_fp8_step((uint16_t)x, (uint16_t)w, fmt == JACK_E5M2, (uint16_t)acc);
        else
            got = (uint32_t)jack_int_step((uint16_t)x, (uint16_t)w, fmt, xs, ws, (int32_t)acc);
        n[fmt]++;
        if (got != exp && bad[fmt]++ < 5)
            printf("fmt %u x %04x w %04x acc %08x signed %u/%u: got %x expected %x\n",
                   fmt, x, w, acc, xs, ws, got, exp);
    }
    fclose(f);
    const char *name[5] = {"", "FP8 E4M3", "FP8 E5M2", "INT8", "INT4"};
    long total_bad = badreq;
    for (int i = 1; i <= 4; i++) {
        printf("%-9s %7ld vectors, %ld mismatches\n", name[i], n[i], bad[i]);
        total_bad += bad[i];
    }
    printf("requant   %7ld vectors, %ld mismatches\n", nreq, badreq);
    return total_bad ? 1 : 0;
}

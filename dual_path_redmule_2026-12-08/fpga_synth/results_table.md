| Variant | DSP slices | LUTs | Flip-flops | DSPs | CARRY4 | WNS at 10 ns | Max clock | Power (W), total / dynamic | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| INT8/INT4-only unit (64-bit inputs) | allowed | 949 | 200 | 0 | 120 | -6.133 ns | 62 MHz | 0.119 / 0.017 | ok |
| INT8/INT4-only unit (64-bit inputs) | off | 949 | 200 | 0 | 120 | -6.133 ns | 62 MHz | 0.119 / 0.017 | ok |
| Jack-style unit, 4 modes (128-bit inputs) | allowed | 7,501 | 324 | 0 | 870 | -95.652 ns | 9 MHz | 0.265 / 0.160 | ok |
| Jack-style unit, 4 modes (128-bit inputs) | off | 7,501 | 324 | 0 | 870 | -95.652 ns | 9 MHz | 0.265 / 0.160 | ok |
| Same unit, one 16-bit element (as in a CE) | allowed | 4,159 | 102 | 0 | 460 | -67.037 ns | 13 MHz | 0.184 / 0.081 | ok |
| Same unit, one 16-bit element (as in a CE) | off | 4,159 | 102 | 0 | 460 | -67.037 ns | 13 MHz | 0.184 / 0.081 | ok |
| Compute element, FP16 FMA only (7fa9fbe8) | allowed | 812 | 136 | 1 | 37 | -9.296 ns | 52 MHz | 0.110 / 0.008 | ok |
| Compute element, FP16 FMA only (7fa9fbe8) | off | 993 | 136 | 0 | 62 | -9.058 ns | 52 MHz | 0.111 / 0.008 | ok |
| Compute element, FP16 + INT8/INT4 | allowed | 1,331 | 169 | 1 | 101 | -9.748 ns | 51 MHz | 0.117 / 0.014 | ok |
| Compute element, FP16 + INT8/INT4 | off | 1,479 | 169 | 0 | 126 | -10.721 ns | 48 MHz | 0.119 / 0.016 | ok |
| Compute element, FP16 + INT8/INT4 + FP8 | allowed | 4,957 | 169 | 1 | 497 | -64.676 ns | 13 MHz | 0.190 / 0.086 | ok |
| Compute element, FP16 + INT8/INT4 + FP8 | off | 5,104 | 169 | 0 | 522 | -64.527 ns | 13 MHz | 0.188 / 0.084 | ok |

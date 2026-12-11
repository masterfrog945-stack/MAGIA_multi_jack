# Out-of-context synthesis and implementation of one variant on the Zynq-7020
# (Zybo Z7-20, xc7z020clg400-1). Written with an AI assistant (Claude).
#
# usage: vivado -mode batch -source synth.tcl -tclargs <variant> <dsp: on|off> [period_ns]
#   unit_full  the Jack-style unit, all four modes, 128-bit inputs (register wrapper)
#   unit_16    the same unit fed one 16-bit element of x and w, as in a compute element
#   unit_int   the earlier INT8/INT4-only unit, 64-bit inputs (register wrapper)
#   ce_fp16    RedMulE's compute element at 7fa9fbe8: FP16 FMA only (NumPipeRegs = 1, as in MAGIA)
#   ce_dual    the patched compute element: FP16 FMA + Jack-style unit, 32-bit partial sum
# "off" forbids DSP slices (synth_design -max_dsp 0), so all multipliers become LUTs.

set variant [lindex $argv 0]
set dsp     [lindex $argv 1]
set period  [expr {[llength $argv] > 2 ? [lindex $argv 2] : 10.0}]
set root    [file normalize [file dirname [info script]]]
set src     $root/src
set part    xc7z020clg400-1
set out     $root/runs/${variant}_dsp${dsp}
file mkdir $out

# tc_clk_xilinx.sv is tech_cells_generic's FPGA version: its clock gate passes the clock
# through, so clock gating is not modelled on the FPGA.
set common [list \
  $src/common/cf_math_pkg.sv $src/common/fpnew_pkg.sv $src/common/hwpe_stream_package.sv \
  $src/common/hci_package.sv $src/common/lzc.sv $src/common/fpnew_classifier.sv \
  $src/common/fpnew_rounding.sv $src/common/tc_clk_xilinx.sv $src/common/cluster_clk_cells.sv]

set generics {}
switch -- $variant {
  unit_full { set files [list $src/patched/jack_unit.sv $src/wrappers/jack_wrappers.sv]; set top jack_unit_reg }
  unit_16   { set files [list $src/patched/jack_unit.sv $src/wrappers/jack_wrappers.sv]; set top jack_unit16_reg }
  unit_int  { set files [list $src/intonly/jack_int_unit.sv $src/patched/jack_unit.sv $src/wrappers/jack_wrappers.sv]; set top jack_int_unit_reg }
  ce_fp16   { set files [concat $common [list $src/orig/redmule_pkg.sv $src/orig/redmule_fma.sv \
                $src/orig/redmule_noncomp.sv $src/orig/redmule_ce.sv $src/wrappers/ce_fp16_wrap.sv]]
              set top ce_fp16_wrap }
  ce_dual   { set files [concat $common [list $src/patched/redmule_pkg.sv $src/patched/jack_unit.sv \
                $src/patched/redmule_fma.sv $src/patched/redmule_noncomp.sv \
                $src/patched/redmule_jack_fma.sv $src/patched/redmule_ce.sv $src/wrappers/ce_dual_wrap.sv]]
              set top ce_dual_wrap }
  ce_int    { set files [concat $common [list $src/patched/redmule_pkg.sv $src/patched/jack_unit.sv \
                $src/patched/redmule_fma.sv $src/patched/redmule_noncomp.sv \
                $src/patched/redmule_jack_fma.sv $src/patched/redmule_ce.sv $src/wrappers/ce_dual_wrap.sv]]
              set top ce_dual_wrap; set generics {IntOnly=1} }
  default  { puts "ERROR: unknown variant $variant"; exit 1 }
}

# Constraints: one clock on clk_i; inputs and outputs timed against it with zero
# external delay (in RedMulE the compute element's neighbours are registers).
set xdc $out/clock.xdc
set fh [open $xdc w]
puts $fh "create_clock -name clk -period $period \[get_ports clk_i\]"
puts $fh "set_input_delay -clock clk 0 \[get_ports -filter {DIRECTION == IN && NAME != \"clk_i\"}\]"
puts $fh "set_output_delay -clock clk 0 \[all_outputs\]"
close $fh

set_part $part
read_verilog -sv $files
read_xdc -mode out_of_context $xdc

set opts [list -top $top -part $part -mode out_of_context -include_dirs [list $src/include]]
foreach g $generics { lappend opts -generic $g }
if {$dsp eq "off"} { lappend opts -max_dsp 0 }
synth_design {*}$opts

report_utilization    -file $out/util_synth.rpt
report_timing_summary -file $out/timing_synth.rpt -max_paths 3

opt_design
place_design
route_design

report_utilization    -file $out/util_route.rpt
report_timing_summary -file $out/timing_route.rpt -max_paths 3
report_power          -file $out/power_route.rpt
puts "RUN_DONE $variant $dsp"

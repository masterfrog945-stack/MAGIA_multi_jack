set(TEST_NAME resnet8_jack_w4a4)
add_executable(${TEST_NAME} main.c)
target_compile_options(${TEST_NAME} PRIVATE -O2 -fno-builtin -ffp-contract=off)
target_link_libraries(${TEST_NAME} PUBLIC runtime hal)

option(JACK_DIAGNOSTICS "Instrument and verify each integer MAC layer" OFF)
if(JACK_DIAGNOSTICS)
    target_compile_definitions(${TEST_NAME} PRIVATE JACK_DIAGNOSTICS=1)
endif()

option(HAQ_MIXED "Per-layer W4A4/W8A8 on the mixed RedMulE (needs haq_mac.h)" OFF)
if(HAQ_MIXED)
    target_compile_definitions(${TEST_NAME} PRIVATE HAQ_MIXED=1)
endif()
option(HAQ_DUALPATH "Program the dual-path RedMulE fields (jack_fmt, signedness, shift)" OFF)
if(HAQ_DUALPATH)
    target_compile_definitions(${TEST_NAME} PRIVATE HAQ_DUALPATH=1)
endif()
option(HAQ_OUTSHIFT "One job per block with the dual-path output shift (fixture from --out-shift)" OFF)
if(HAQ_OUTSHIFT)
    target_compile_definitions(${TEST_NAME} PRIVATE HAQ_OUTSHIFT=1)
endif()
option(HAQ_FP16 "Build the FP16 path (all-FP16 policy); integer policies leave it out" OFF)
if(HAQ_FP16)
    target_compile_definitions(${TEST_NAME} PRIVATE HAQ_FP16=1)
endif()
option(HAQ_PACKWORD "Integer im2col: build each packed word in a register, one store" OFF)
if(HAQ_PACKWORD)
    target_compile_definitions(${TEST_NAME} PRIVATE HAQ_PACKWORD=1)
endif()
option(HAQ_HWC "Integer path: packed HWC code plane, channel-inner K (fixture from --hwc)" OFF)
if(HAQ_HWC)
    target_compile_definitions(${TEST_NAME} PRIVATE HAQ_HWC=1)
endif()
option(HAQ_SELFTEST "Sweep the integer modes over K on RedMulE, then stop" OFF)
if(HAQ_SELFTEST)
    target_compile_definitions(${TEST_NAME} PRIVATE HAQ_SELFTEST=1)
endif()

option(JACK_ZFINX "Use the CV32E40P FPU for FP32 add/multiply/convert" OFF)
set(jack_isa rv32imc_zicsr)
if(JACK_ZFINX)
    set(jack_isa rv32imc_zicsr_zfinx)
    target_compile_definitions(${TEST_NAME} PRIVATE JACK_ZFINX=1)
endif()
# The SDK appends its own -march to target-wide options. Keep the application's
# choice last so the software-FP32 build does not emit hardware FP instructions.
set_property(SOURCE main.c APPEND PROPERTY COMPILE_OPTIONS "-march=${jack_isa}")

execute_process(
    COMMAND ${CMAKE_C_COMPILER} -march=rv32imc_zicsr -mabi=ilp32 -print-libgcc-file-name
    OUTPUT_VARIABLE JACK_SOFTFLOAT_LIB OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND ${CMAKE_C_COMPILER} -march=rv32imc_zicsr -mabi=ilp32 -print-file-name=libm.a
    OUTPUT_VARIABLE JACK_SOFTMATH_LIB OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
target_link_libraries(${TEST_NAME} PRIVATE ${JACK_SOFTMATH_LIB} ${JACK_SOFTFLOAT_LIB})

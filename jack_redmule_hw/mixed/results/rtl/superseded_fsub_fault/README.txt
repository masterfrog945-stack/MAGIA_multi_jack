These runs predate the fsub.s workaround (sub_f32 in main.c): BatchNorm outputs were wrong,
so every node after node 0 reports bad>0 and the result is FAIL. They are kept only for the
firmware-version cycle counts quoted in resnet8_redmule/haq/README.md (RTL bring-up findings).

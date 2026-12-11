puts "VIVADO_VERSION [version -short]"
set p [get_parts -quiet xc7z020clg400-1]
puts "PART_FOUND <$p>"
puts "ZYNQ_PARTS [llength [get_parts -quiet xc7z*]]"

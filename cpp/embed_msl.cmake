file(READ ${IN} SRC)
file(WRITE ${OUT} "// generated from metal/kernels.metal\n#pragma once\nstatic const char* kMetalSource = R\"FQMSL(${SRC})FQMSL\";\n")

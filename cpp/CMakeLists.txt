cmake_minimum_required(VERSION 3.20)
project(fastqwen CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Apple M-series: ARMv8.6+ with FP16/BF16/I8MM/FHM. -mcpu=native picks the exact core.
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -mcpu=native -ffp-contract=fast")
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O3 -DNDEBUG -mcpu=native -fobjc-arc")

# Embed the shared Metal shader source (../metal/kernels.metal) as a C string.
set(FQ_MSL ${CMAKE_CURRENT_SOURCE_DIR}/../metal/kernels.metal)
set(FQ_MSL_H ${CMAKE_CURRENT_BINARY_DIR}/kernels_metal_src.h)
add_custom_command(OUTPUT ${FQ_MSL_H}
  COMMAND ${CMAKE_COMMAND} -DIN=${FQ_MSL} -DOUT=${FQ_MSL_H} -P ${CMAKE_CURRENT_SOURCE_DIR}/embed_msl.cmake
  DEPENDS ${FQ_MSL} ${CMAKE_CURRENT_SOURCE_DIR}/embed_msl.cmake)

add_library(fq_core STATIC
  src/model.cpp
  src/kernels.cpp
  src/safetensors.cpp
  src/tokenizer.cpp
  src/metal_model.mm
  src/vision.mm
  src/vision_ane.mm
  src/generate.cpp
  src/chat.cpp
  src/http.cpp
  ${FQ_MSL_H})
target_include_directories(fq_core PUBLIC ${CMAKE_CURRENT_BINARY_DIR})
set_source_files_properties(src/metal_model.mm src/vision.mm src/vision_ane.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
target_link_libraries(fq_core PUBLIC "-framework Accelerate" "-framework Metal" "-framework Foundation"
  "-framework ImageIO" "-framework CoreGraphics" "-framework CoreML")

# packaged CLI / server
add_executable(fastqwen src/fastqwen.cpp)
target_link_libraries(fastqwen fq_core)

# development driver (validation dumps, benchmarks)
add_executable(fastqwen-cpp src/main.cpp)
target_link_libraries(fastqwen-cpp fq_core)

add_executable(tokenize-test src/tokenize_test.cpp src/tokenizer.cpp)

install(TARGETS fastqwen RUNTIME DESTINATION bin)

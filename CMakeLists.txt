cmake_minimum_required(VERSION 3.18)
project(BlockFastNMS CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80")

# Find CUDA
find_package(CUDA REQUIRED)

# TensorRT paths
set(TensorRT_INCLUDE_DIR /usr/include/x86_64-linux-gnu CACHE STRING "TensorRT include path")
set(TensorRT_LIB_DIR /usr/local/lib CACHE STRING "TensorRT library path")

# Include directories
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${TensorRT_INCLUDE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
link_directories(${TensorRT_LIB_DIR})

set(BENCHMARK_SOURCES
    nms_benchmark_kernel.cu
)

# Create spatial vs nonBlock benchmark executable
cuda_add_executable(spatial_vs_nonblock spatial_vs_nonblock_benchmark.cpp ${BENCHMARK_SOURCES})
target_link_libraries(spatial_vs_nonblock
    ${CUDA_LIBRARIES}
)
set_target_properties(spatial_vs_nonblock PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)


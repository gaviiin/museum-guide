cmake_minimum_required(VERSION 3.16)
project(mge CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra)

add_library(mge STATIC src/index.cpp src/mge_c.cpp)
target_include_directories(mge PUBLIC include PRIVATE src)

add_executable(mge_cli tools/mge_cli.cpp)
target_link_libraries(mge_cli PRIVATE mge)
target_include_directories(mge_cli PRIVATE src)

add_executable(bench_search benchmarks/bench_search.cpp)
target_link_libraries(bench_search PRIVATE mge)
target_include_directories(bench_search PRIVATE src)

enable_testing()
foreach(t test_quantize test_index test_store test_c_api)
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} PRIVATE mge)
  target_include_directories(${t} PRIVATE src tests)
  add_test(NAME ${t} COMMAND ${t})
endforeach()

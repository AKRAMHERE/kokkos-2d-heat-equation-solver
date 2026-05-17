cmake_minimum_required(VERSION 3.16)
project(kokkos_hello CXX)

find_package(Kokkos REQUIRED)

add_executable(hello main.cpp)
target_link_libraries(hello Kokkos::kokkos)

add_executable(vector_add vector_add.cpp)

target_link_libraries(vector_add Kokkos::kokkos)

add_executable(benchmark benchmark.cpp)

target_link_libraries(benchmark Kokkos::kokkos)

add_executable(initialize initialize.cpp)

target_link_libraries(initialize Kokkos::kokkos)

add_executable(parallel_for parallel_for.cpp)

target_link_libraries(parallel_for Kokkos::kokkos)

add_executable(compare_parallel compare_parallel.cpp)

target_link_libraries(compare_parallel Kokkos::kokkos)

add_executable(parallel_reduce parallel_reduce.cpp)

target_link_libraries(parallel_reduce Kokkos::kokkos)

add_executable(compare_reduce compare_reduce.cpp)

target_link_libraries(compare_reduce Kokkos::kokkos)

add_executable(parallel_scan parallel_scan.cpp)
target_link_libraries(parallel_scan Kokkos::kokkos)

add_executable(monte_carlo monte_carlo.cpp)
target_link_libraries(monte_carlo Kokkos::kokkos)

add_executable(lbm_m02 lbm_milestone_02.cpp)
target_link_libraries(lbm_m02 Kokkos::kokkos)

add_executable(lbm_m02_t02 lbm_m02_t02.cpp)
target_link_libraries(lbm_m02_t02 Kokkos::kokkos)

add_executable(heat2d heat2D.cpp)
target_link_libraries(heat2d Kokkos::kokkos)

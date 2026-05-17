#include <Kokkos_Core.hpp>
#include <iostream>
#include <vector>
#include <chrono>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        const int N = 100000000;

        // =====================================================
        // SERIAL VERSION
        // =====================================================

        std::vector<double> serial_data(N, 1.0);

        auto serial_start =
            std::chrono::high_resolution_clock::now();

        double serial_sum = 0.0;

        for(int i = 0; i < N; i++)
        {
            serial_sum += serial_data[i];
        }

        auto serial_end =
            std::chrono::high_resolution_clock::now();

        double serial_time =
            std::chrono::duration<double>(
                serial_end - serial_start).count();

        // =====================================================
        // KOKKOS VERSION
        // =====================================================

        Kokkos::View<double*> data("data", N);

        Kokkos::parallel_for(
            "Initialize",
            N,
            KOKKOS_LAMBDA(const int i)
            {
                data(i) = 1.0;
            });

        Kokkos::fence();

        double kokkos_sum = 0.0;

        auto kokkos_start =
            std::chrono::high_resolution_clock::now();

        Kokkos::parallel_reduce(
            "SumReduction",
            N,
            KOKKOS_LAMBDA(const int i,
                          double& local_sum)
            {
                local_sum += data(i);
            },
            kokkos_sum);

        Kokkos::fence();

        auto kokkos_end =
            std::chrono::high_resolution_clock::now();

        double kokkos_time =
            std::chrono::duration<double>(
                kokkos_end - kokkos_start).count();

        // =====================================================
        // RESULTS
        // =====================================================

        std::cout << "Serial Sum   : "
                  << serial_sum
                  << "\n";

        std::cout << "Kokkos Sum   : "
                  << kokkos_sum
                  << "\n";

        std::cout << "Serial Time  : "
                  << serial_time
                  << " seconds\n";

        std::cout << "Kokkos Time  : "
                  << kokkos_time
                  << " seconds\n";

        std::cout << "Speedup      : "
                  << serial_time / kokkos_time
                  << "x\n";
    }

    Kokkos::finalize();

    return 0;
}

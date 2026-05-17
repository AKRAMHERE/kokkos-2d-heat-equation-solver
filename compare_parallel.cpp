#include <Kokkos_Core.hpp>
#include <iostream>
#include <vector>
#include <chrono>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        const int N = 100000000;

        // =========================================================
        // SERIAL VERSION
        // =========================================================

        std::vector<int> serial_data(N);

        auto serial_start =
            std::chrono::high_resolution_clock::now();

        for(int i = 0; i < N; i++)
        {
            serial_data[i] = i * 2;
        }

        auto serial_end =
            std::chrono::high_resolution_clock::now();

        double serial_time =
            std::chrono::duration<double>(
                serial_end - serial_start).count();

        // =========================================================
        // KOKKOS VERSION
        // =========================================================

        Kokkos::View<int*> kokkos_data("kokkos_data", N);

        Kokkos::fence();

        auto kokkos_start =
            std::chrono::high_resolution_clock::now();

        Kokkos::parallel_for(
            "InitializeArray",
            N,
            KOKKOS_LAMBDA(const int i)
            {
                kokkos_data(i) = i * 2;
            });

        Kokkos::fence();

        auto kokkos_end =
            std::chrono::high_resolution_clock::now();

        double kokkos_time =
            std::chrono::duration<double>(
                kokkos_end - kokkos_start).count();

        // =========================================================
        // VERIFY
        // =========================================================

        auto host =
            Kokkos::create_mirror_view(kokkos_data);

        Kokkos::deep_copy(host, kokkos_data);

        bool correct = true;

        for(int i = 0; i < 10; i++)
        {
            if(host(i) != serial_data[i])
            {
                correct = false;
                break;
            }
        }

        // =========================================================
        // RESULTS
        // =========================================================

        std::cout << "Serial Time : "
                  << serial_time
                  << " seconds\n";

        std::cout << "Kokkos Time : "
                  << kokkos_time
                  << " seconds\n";

        std::cout << "Speedup     : "
                  << serial_time / kokkos_time
                  << "x\n";

        std::cout << "Correctness : "
                  << (correct ? "PASS" : "FAIL")
                  << "\n";
    }

    Kokkos::finalize();

    return 0;
}

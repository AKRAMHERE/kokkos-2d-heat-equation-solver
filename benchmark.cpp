#include <Kokkos_Core.hpp>
#include <iostream>
#include <vector>
#include <chrono>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        const int N = 100000000;

        // =========================
        // SERIAL VERSION
        // =========================

        std::vector<double> A(N);
        std::vector<double> B(N);
        std::vector<double> C(N);

        auto start_serial =
            std::chrono::high_resolution_clock::now();

        for(int i = 0; i < N; i++)
        {
            A[i] = i * 1.0;
            B[i] = i * 2.0;
        }

        for(int i = 0; i < N; i++)
        {
            C[i] = A[i] + B[i];
        }

        auto end_serial =
            std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> serial_time =
            end_serial - start_serial;

        std::cout << "\nSerial Time: "
                  << serial_time.count()
                  << " seconds\n";

        // =========================
        // KOKKOS VERSION
        // =========================

        Kokkos::View<double*> d_A("A", N);
        Kokkos::View<double*> d_B("B", N);
        Kokkos::View<double*> d_C("C", N);

        auto start_kokkos =
            std::chrono::high_resolution_clock::now();

        Kokkos::parallel_for(
            "Init",
            N,
            KOKKOS_LAMBDA(const int i)
            {
                d_A(i) = i * 1.0;
                d_B(i) = i * 2.0;
            });

        Kokkos::parallel_for(
            "Add",
            N,
            KOKKOS_LAMBDA(const int i)
            {
                d_C(i) = d_A(i) + d_B(i);
            });

        Kokkos::fence();

        auto end_kokkos =
            std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> kokkos_time =
            end_kokkos - start_kokkos;

        std::cout << "Kokkos Time: "
                  << kokkos_time.count()
                  << " seconds\n";

        // =========================
        // SPEEDUP
        // =========================

        double speedup =
            serial_time.count() / kokkos_time.count();

        std::cout << "Speedup: "
                  << speedup
                  << "x\n";
    }

    Kokkos::finalize();

    return 0;
}

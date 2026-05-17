#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        const int N = 1000;

        Kokkos::View<double*> data("data", N);

        Kokkos::parallel_for(
            N,
            KOKKOS_LAMBDA(const int i)
            {
                data(i) = 1.0;
            });

        double sum = 0.0;

        Kokkos::parallel_reduce(
            "SumReduction",
            N,
            KOKKOS_LAMBDA(const int i, double& local_sum)
            {
                local_sum += data(i);
            },
            sum);

        std::cout << "Sum = " << sum << "\n";
    }

    Kokkos::finalize();
}

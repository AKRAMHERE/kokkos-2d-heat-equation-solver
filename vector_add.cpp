#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        const int N = 10;

        Kokkos::View<int*> A("A", N);
        Kokkos::View<int*> B("B", N);
        Kokkos::View<int*> C("C", N);

        Kokkos::parallel_for(
            "Init",
            N,
            KOKKOS_LAMBDA(const int i)
            {
                A(i) = i;
                B(i) = i * 2;
            });

        Kokkos::parallel_for(
            "VectorAdd",
            N,
            KOKKOS_LAMBDA(const int i)
            {
                C(i) = A(i) + B(i);
            });

        auto C_host = Kokkos::create_mirror_view(C);

        Kokkos::deep_copy(C_host, C);

        for(int i = 0; i < N; i++)
        {
            std::cout << "C[" << i << "] = "
                      << C_host(i) << std::endl;
        }
    }

    Kokkos::finalize();

    return 0;
}

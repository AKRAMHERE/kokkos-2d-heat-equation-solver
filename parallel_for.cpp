#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        const int N = 10;

        Kokkos::View<int*> data("data", N);

        Kokkos::parallel_for(
            "InitializeArray",
            N,
            KOKKOS_LAMBDA(const int i)
            {
                data(i) = i * 2;
            });

        auto host = Kokkos::create_mirror_view(data);

        Kokkos::deep_copy(host, data);

        for(int i = 0; i < N; i++)
        {
            std::cout << host(i) << "\n";
        }
    }

    Kokkos::finalize();
}

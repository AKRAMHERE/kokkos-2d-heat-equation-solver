#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        const int N = 10;

        Kokkos::View<int*> prefix("prefix", N);

        Kokkos::parallel_scan(
            N,
            KOKKOS_LAMBDA(const int i,
                          int& update,
                          const bool final_pass)
            {
                update += i;

                if(final_pass)
                {
                    prefix(i) = update;
                }
            });

        auto host = Kokkos::create_mirror_view(prefix);

        Kokkos::deep_copy(host, prefix);

        for(int i = 0; i < N; i++)
        {
            std::cout << host(i) << "\n";
        }
    }

    Kokkos::finalize();
}

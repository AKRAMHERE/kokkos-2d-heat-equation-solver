#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);

    {
        std::cout << "Kokkos initialized\n";

        std::cout << "Default execution space: "
                  << Kokkos::DefaultExecutionSpace::name()
                  << "\n";

        std::cout << "Concurrency: "
                  << Kokkos::DefaultExecutionSpace().concurrency()
                  << "\n";
    }

    Kokkos::finalize();

    return 0;
}

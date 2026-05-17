#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <cstdio>

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        const int N = 10'000'000;

        // --- RNG pool (one internal state per hardware thread / CUDA warp lane) ---
        Kokkos::Random_XorShift64_Pool<> pool(/*seed=*/98765);

        // --- Reduction: count points inside unit circle ---
        long hits = 0;

        Kokkos::parallel_reduce(
            "monte_carlo_pi",
            N,
            KOKKOS_LAMBDA(int /*i*/, long& local_hits) {
                // Acquire per-thread RNG state
                auto gen = pool.get_state();

                const double x = gen.drand(0.0, 1.0);
                const double y = gen.drand(0.0, 1.0);

                if (x * x + y * y < 1.0) ++local_hits;

                pool.free_state(gen);
            },
            hits   // Kokkos automatically reduces local_hits → hits
        );

        const double pi_estimate = 4.0 * static_cast<double>(hits) / N;

        printf("Samples : %d\n",    N);
        printf("Hits     : %ld\n",  hits);
        printf("π estimate: %.6f\n", pi_estimate);
        printf("Error    : %.2e\n",  pi_estimate - 3.14159265358979);
    }
    Kokkos::finalize();
    return 0;
}

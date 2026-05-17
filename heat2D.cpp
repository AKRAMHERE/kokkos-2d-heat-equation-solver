// =============================================================================
//  2D Heat Equation Solver using Kokkos
//  Explicit Finite Difference Method (Forward Euler in time, Central Diff in space)
//
//  PDE:  ∂u/∂t = α ( ∂²u/∂x² + ∂²u/∂y² )
//
//  Discretization (explicit / FTCS scheme):
//  u[i][j]^{n+1} = u[i][j]^n
//                  + r * ( u[i+1][j] + u[i-1][j]
//                        + u[i][j+1] + u[i][j-1]
//                        - 4 * u[i][j] )
//
//  where  r = α * dt / dx²
//
//  Stability condition (von Neumann):  r <= 0.25   (for 2D)
// =============================================================================

// --- Standard headers ---
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

// --- Kokkos header (pulls in everything) ---
#include <Kokkos_Core.hpp>

// =============================================================================
//  SIMULATION PARAMETERS  (all in one place for easy modification)
// =============================================================================
constexpr int    NX    = 100;    // Grid points in x-direction
constexpr int    NY    = 100;    // Grid points in y-direction
constexpr double ALPHA = 0.01;   // Thermal diffusivity [m²/s]
constexpr double DX    = 1.0;    // Grid spacing in x  [m]
constexpr double DY    = 1.0;    // Grid spacing in y  [m]
constexpr int    NSTEP = 1000;   // Number of time steps
constexpr int    PRINT_EVERY = 100; // Print progress interval

// Stability: r = alpha * dt / dx^2 <= 0.25
// => dt <= 0.25 * dx^2 / alpha
// We use 0.24 (a little under the limit) to stay stable
constexpr double R     = 0.24;                   // stability parameter r
constexpr double DT    = R * DX * DX / ALPHA;    // time step derived from r

// =============================================================================
//  KOKKOS CONCEPTS EXPLAINED
// =============================================================================
//
//  Kokkos::View<double**>
//  -----------------------
//  A multi-dimensional array abstraction that manages memory for you.
//  - Works on CPU (host) and GPU (device) transparently.
//  - The default memory space matches the default execution space
//    (OpenMP → HostSpace, CUDA → CudaSpace, etc.)
//  - Ownership model: Views are reference-counted; no manual new/delete.
//
//  Kokkos::parallel_for
//  ----------------------
//  Replaces a regular for-loop with a parallel version.
//  The runtime distributes iterations across threads automatically.
//  You provide a "functor" (lambda or struct with operator()).
//
//  Kokkos::MDRangePolicy<Kokkos::Rank<2>>
//  -----------------------------------------
//  A 2D iteration policy: iterates over a 2D index space (i, j).
//  Much like nested for-loops but parallelised over both dimensions.
//
// =============================================================================

int main(int argc, char* argv[])
{
    // =========================================================================
    //  1. INITIALIZE KOKKOS
    //     Must be the first Kokkos call. Initialises the runtime, thread pool,
    //     and device contexts.  Kokkos::finalize() at the end releases them.
    // =========================================================================
    Kokkos::initialize(argc, argv);
    {
        // Put everything in a scope block so Views are destroyed BEFORE
        // Kokkos::finalize() — otherwise the destructor would run after
        // the runtime has been torn down, causing undefined behaviour.

        // =====================================================================
        //  2. PRINT SIMULATION INFO
        // =====================================================================
        printf("=====================================================\n");
        printf("  2D Heat Equation Solver  (Kokkos / Explicit FD)\n");
        printf("=====================================================\n");
        printf("  Grid          : %d x %d\n", NX, NY);
        printf("  Alpha         : %.4f\n", ALPHA);
        printf("  dx = dy       : %.4f\n", DX);
        printf("  dt            : %.6f  (r = %.2f)\n", DT, R);
        printf("  Steps         : %d\n", NSTEP);
        printf("  Execution sp. : %s\n",
               Kokkos::DefaultExecutionSpace::name());
        printf("=====================================================\n\n");

        // =====================================================================
        //  3. ALLOCATE TEMPERATURE ARRAYS  — double buffering
        //
        //  We keep TWO views:
        //    u_cur  — temperature at time-step n   (read from)
        //    u_nxt  — temperature at time-step n+1 (write to)
        //  After every step we swap them, so u_cur always holds the latest data.
        //
        //  Kokkos::View<double**> → 2D array of double
        //  Layout defaults to LayoutRight (row-major) on CPU, matching C style.
        // =====================================================================
        Kokkos::View<double**> u_cur("u_cur", NX, NY);  // current temperature
        Kokkos::View<double**> u_nxt("u_nxt", NX, NY);  // next-step temperature

        // =====================================================================
        //  4. INITIALIZE BOUNDARY CONDITIONS AND HOTSPOT
        //
        //  Boundary: edges stay at 0 (Dirichlet BC) — the default is already 0
        //            because Kokkos zero-initialises Views.
        //  Hotspot : centre cell set to 100.
        //
        //  We do this on the host (deep_copy below handles device if needed).
        // =====================================================================

        // Get a host mirror (a CPU-accessible copy) of u_cur.
        // For the OpenMP backend host-mirror == the view itself, but this
        // pattern keeps the code portable to GPU backends too.
        auto u_host = Kokkos::create_mirror_view(u_cur);

        // Zero everything first (boundary stays 0 throughout)
        Kokkos::deep_copy(u_host, 0.0);

        // Place a 3x3 hotspot in the centre of the grid
        int cx = NX / 2;
        int cy = NY / 2;
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj)
                u_host(cx + di, cy + dj) = 100.0;

        // Copy from host mirror → device View (no-op for CPU backends)
        Kokkos::deep_copy(u_cur, u_host);

        // =====================================================================
        //  5. TIME-STEPPING LOOP
        //
        //  Explicit Forward Euler:
        //    u_nxt[i][j] = u_cur[i][j]
        //                  + r * ( u_cur[i+1][j] + u_cur[i-1][j]
        //                        + u_cur[i][j+1] + u_cur[i][j-1]
        //                        - 4 * u_cur[i][j] )
        //
        //  We skip the boundary rows/columns (indices 0 and N-1) so that the
        //  zero-temperature Dirichlet BC is automatically preserved.
        // =====================================================================

        // Build the 2D range once outside the loop — avoids re-construction
        // every iteration.
        //
        // MDRangePolicy<Rank<2>>({lo_i, lo_j}, {hi_i, hi_j})
        //   → iterates i ∈ [1, NX-1),  j ∈ [1, NY-1)
        //   → interior points only (boundaries left at 0)
        using Policy2D = Kokkos::MDRangePolicy<Kokkos::Rank<2>>;
        Policy2D interior({1, 1}, {NX - 1, NY - 1});

        for (int step = 0; step < NSTEP; ++step)
        {
            // -----------------------------------------------------------------
            //  PARALLEL KERNEL — updates every interior cell simultaneously
            //
            //  Kokkos::parallel_for(policy, lambda)
            //  The lambda receives the 2D index (i, j).
            //  KOKKOS_LAMBDA is a macro that adds the right capture qualifiers
            //  so the lambda can be executed on a GPU if needed.
            // -----------------------------------------------------------------
            Kokkos::parallel_for("heat2d_step", interior,
                KOKKOS_LAMBDA(const int i, const int j)
                {
                    // Explicit finite difference stencil
                    // (5-point Laplacian, scaled by r)
                    u_nxt(i, j) = u_cur(i, j)
                                + R * (  u_cur(i + 1, j)   // right neighbour
                                       + u_cur(i - 1, j)   // left  neighbour
                                       + u_cur(i, j + 1)   // top   neighbour
                                       + u_cur(i, j - 1)   // bottom neighbour
                                       - 4.0 * u_cur(i, j) // centre (×4 from Laplacian)
                                      );
                });

            // Kokkos::fence() ensures all parallel work is done before the
            // swap.  Required so we don't swap while the kernel still runs.
            Kokkos::fence();

            // -----------------------------------------------------------------
            //  BUFFER SWAP — O(1), just swaps internal pointers (no data copy)
            // -----------------------------------------------------------------
            auto tmp = u_cur;
            u_cur    = u_nxt;
            u_nxt    = tmp;

            // -----------------------------------------------------------------
            //  PROGRESS REPORTING — compute max temperature every N steps
            // -----------------------------------------------------------------
            if ((step + 1) % PRINT_EVERY == 0)
            {
                // Reduce to find the maximum temperature across all cells
                double max_temp = 0.0;
                Kokkos::parallel_reduce("max_temp",
                    Kokkos::RangePolicy<>(0, NX * NY),
                    KOKKOS_LAMBDA(const int k, double& lmax)
                    {
                        int ii = k / NY;
                        int jj = k % NY;
                        double v = u_cur(ii, jj);
                        if (v > lmax) lmax = v;
                    },
                    Kokkos::Max<double>(max_temp));

                printf("  Step %4d / %d   |  max temperature = %.4f\n",
                       step + 1, NSTEP, max_temp);
            }
        } // end time loop

        // =====================================================================
        //  6. SAVE RESULT TO CSV
        //
        //  Copy the final View back to the host and write row-by-row.
        //  Each row in the CSV corresponds to one row of the grid (x index).
        // =====================================================================
        Kokkos::deep_copy(u_host, u_cur);

        const char* csv_path = "/mnt/user-data/outputs/final_temperature.csv";
        std::ofstream csv(csv_path);
        if (!csv.is_open()) {
            // fallback to local if output dir not writable
            csv_path = "final_temperature.csv";
            csv.open(csv_path);
        }

        for (int i = 0; i < NX; ++i)
        {
            for (int j = 0; j < NY; ++j)
            {
                csv << u_host(i, j);
                if (j < NY - 1) csv << ",";
            }
            csv << "\n";
        }
        csv.close();
        printf("\n  ✓  Saved final temperature field → final_temperature.csv\n");

    } // Views go out of scope here and memory is released

    // =========================================================================
    //  7. FINALIZE KOKKOS  (must come after all Views are destroyed)
    // =========================================================================
    Kokkos::finalize();
    return 0;
}

#include <Kokkos_Core.hpp>
#include <iostream>
#include <fstream>
#include <vector>

// 3D View for f(x, y, i), 2D for rho(x, y), 3D for v(x, y, dim)
typedef Kokkos::View<double***> View3D;
typedef Kokkos::View<double**> View2D;

// D2Q9 constant velocities
const double cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
const double cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};

// 1. DENSITY CALCULATION
void compute_density(View3D f, View2D rho, int NX, int NY) {
    auto policy = Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {NX, NY});
    Kokkos::parallel_for("Density", policy, KOKKOS_LAMBDA(int x, int y) {
        double sum = 0.0;
        for (int i = 0; i < 9; ++i) sum += f(x, y, i);
        rho(x, y) = sum;
    });
}

// 2. VELOCITY CALCULATION
void compute_velocity(View3D f, View2D rho, View3D v, int NX, int NY) {
    auto policy = Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {NX, NY});
    Kokkos::parallel_for("Velocity", policy, KOKKOS_LAMBDA(int x, int y) {
        double vx = 0.0, vy = 0.0;
        for (int i = 0; i < 9; ++i) {
            vx += f(x, y, i) * cx[i];
            vy += f(x, y, i) * cy[i];
        }
        if (rho(x, y) > 1e-10) {
            v(x, y, 0) = vx / rho(x, y);
            v(x, y, 1) = vy / rho(x, y);
        }
    });
}

// 3. STREAMING (SHIFTS f ACCORDING TO DIRECTION)
void streaming(View3D f_old, View3D f_new, int NX, int NY) {
    auto policy = Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {NX, NY, 9});
    Kokkos::parallel_for("Streaming", policy, KOKKOS_LAMBDA(int x, int y, int i) {
        // Periodic boundary conditions: if it goes off one side, it comes in the other
        int next_x = (x + (int)cx[i] + NX) % NX;
        int next_y = (y + (int)cy[i] + NY) % NY;
        f_new(next_x, next_y, i) = f_old(x, y, i);
    });
}

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        int NX = 15, NY = 10;
        View3D f("f", NX, NY, 9);
        View3D f_temp("f_temp", NX, NY, 9);
        View2D rho("rho", NX, NY);
        View3D v("v", NX, NY, 2);

        // INITIALIZATION: Fill with random-ish data
        Kokkos::parallel_for("Init", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {NX, NY, 9}), 
            KOKKOS_LAMBDA(int x, int y, int i) {
            f(x, y, i) = 1.0 + 0.1 * x; // Just some gradient to see movement
        });

        // RUN ONE STEP
        compute_density(f, rho, NX, NY);
        compute_velocity(f, rho, v, NX, NY);
        streaming(f, f_temp, NX, NY); // Moves particles to f_temp

        // OUTPUT TO CSV FOR PYTHON
        auto h_v = Kokkos::create_mirror_view(v);
        Kokkos::deep_copy(h_v, v);
        
        std::ofstream file("velocity_field.csv");
        file << "x,y,vx,vy\n";
        for(int x=0; x<NX; ++x) {
            for(int y=0; y<NY; ++y) {
                file << x << "," << y << "," << h_v(x,y,0) << "," << h_v(x,y,1) << "\n";
            }
        }
        std::cout << "Done! velocity_field.csv created." << std::endl;
    }
    Kokkos::finalize();
    return 0;
}

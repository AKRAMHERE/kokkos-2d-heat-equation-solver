#include <Kokkos_Core.hpp>
#include <iostream>
#include <fstream>
#include <cmath>

typedef Kokkos::View<double***> View3D;
typedef Kokkos::View<double**> View2D;

// D2Q9 constants
const double cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
const double cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
const double w[9]  = {4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0};

void run_lbm_step(View3D f, View3D f_new, View2D rho, View3D v, int NX, int NY) {
    double tau = 0.8; // Relaxation time (viscosity)
    auto policy = Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {NX, NY});

    Kokkos::parallel_for("LBM_Step", policy, KOKKOS_LAMBDA(int x, int y) {
        // 1. MACROSCOPIC VARS (Density & Velocity)
        double r = 0.0, ux = 0.0, uy = 0.0;
        for (int i = 0; i < 9; ++i) {
            r  += f(x, y, i);
            ux += f(x, y, i) * cx[i];
            uy += f(x, y, i) * cy[i];
        }
        rho(x, y) = r;
        if (r > 1e-10) { ux /= r; uy /= r; }
        v(x, y, 0) = ux; v(x, y, 1) = uy;

        // 2. COLLISION & STREAMING
        for (int i = 0; i < 9; ++i) {
            double cu = 3.0 * (cx[i] * ux + cy[i] * uy);
            double u2 = 1.5 * (ux*ux + uy*uy);
            double feq = w[i] * r * (1.0 + cu + 0.5*cu*cu - u2);
            
            // Collision math
            double f_post = f(x, y, i) - (f(x, y, i) - feq) / tau;
            
            // Streaming (Periodic boundaries)
            int nx = (x + (int)cx[i] + NX) % NX;
            int ny = (y + (int)cy[i] + NY) % NY;
            f_new(nx, ny, i) = f_post;
        }
    });
}

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        int NX = 15, NY = 10;
        View3D f("f", NX, NY, 9), f_new("f_new", NX, NY, 9);
        View2D rho("rho", NX, NY);
        View3D v("v", NX, NY, 2);

        // INITIALIZE: A big "splash" in the center (x=7, y=5)
        Kokkos::parallel_for("Init", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0,0}, {NX,NY}), 
            KOKKOS_LAMBDA(int x, int y) {
            double dist = (x-7)*(x-7) + (y-5)*(y-5);
            double r = 1.0 + 2.0 * exp(-dist / 2.0); // High density pulse
            for(int i=0; i<9; ++i) f(x, y, i) = w[i] * r;
        });

        // TIME LOOP: Run for 200 steps
        for(int t = 0; t < 200; ++t) {
            run_lbm_step(f, f_new, rho, v, NX, NY);
            Kokkos::deep_copy(f, f_new); // Move 'new' to 'current' for next round
        }

        // OUTPUT (Bring back to CPU)
        auto h_v = Kokkos::create_mirror_view(v);
        Kokkos::deep_copy(h_v, v);
        std::ofstream file("velocity_field.csv");
        file << "x,y,vx,vy\n";
        for(int x=0; x<NX; ++x) 
            for(int y=0; y<NY; ++y) 
                file << x << "," << y << "," << h_v(x,y,0) << "," << h_v(x,y,1) << "\n";
    }
    Kokkos::finalize();
    return 0;
}

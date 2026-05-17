# Kokkos 2D Heat Equation Solver

High-performance 2D Heat Equation Solver implemented in C++ using the Kokkos parallel programming model and the Explicit Finite Difference Method (FTCS Scheme).

The project demonstrates:
- Parallel stencil computation
- Numerical PDE solving
- Kokkos multidimensional Views
- CPU/GPU portable parallelism
- Explicit finite difference schemes
- Scientific computing workflows

---

# Governing Equation

The 2D Heat Equation:

:contentReference[oaicite:0]{index=0}

Where:
- \(u\) → temperature
- \(\alpha\) → thermal diffusivity

---

# Numerical Method

Explicit FTCS (Forward Time Central Space):

:contentReference[oaicite:1]{index=1}

Stability condition:

:contentReference[oaicite:2]{index=2}

---

# Features

- Parallelized 2D stencil updates using `Kokkos::parallel_for`
- Double-buffered temperature fields
- MDRangePolicy-based 2D iteration
- Automatic CSV export
- Progress monitoring with parallel reductions
- Portable across:
  - OpenMP
  - CUDA
  - HIP
  - Serial backend

---

# File Structure

```text
.
├── heat2D.cpp
├── CMakeLists.txt
├── final_temperature.csv
├── heat2d_result.png
└── README.md
```

---

# Source File

Main implementation:

```text
heat2D.cpp
```

The source contains:
- Full PDE implementation
- Kokkos parallel kernels
- Stability handling
- CSV export
- Extensive engineering comments

:contentReference[oaicite:3]{index=3}

---

# Build Instructions

## 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/kokkos-heat-equation-solver.git
cd kokkos-heat-equation-solver
```

---

## 2. Configure Build

```bash
cmake -S . -B build
```

---

## 3. Compile

```bash
cmake --build build -j$(nproc)
```

---

## 4. Run

```bash
./build/heat2D
```

---

# Example Output

```text
=====================================================
  2D Heat Equation Solver  (Kokkos / Explicit FD)
=====================================================
  Grid          : 100 x 100
  Alpha         : 0.0100
  dx = dy       : 1.0000
  dt            : 24.000000
  Steps         : 1000
=====================================================
```

---

# Parallel Computing Concepts Used

## Kokkos::View

Portable multidimensional array abstraction.

```cpp
Kokkos::View<double**> u_cur("u_cur", NX, NY);
```

---

## Kokkos::parallel_for

Parallel stencil update kernel.

```cpp
Kokkos::parallel_for(...)
```

---

## MDRangePolicy

2D iteration policy for structured grids.

```cpp
Kokkos::MDRangePolicy<Kokkos::Rank<2>>
```

---

# Boundary Conditions

Dirichlet Boundary Conditions:

```text
T = 0 at all boundaries
```

Initial hotspot:
- 3×3 heated region at grid center
- Initial temperature = 100

---

# Output

The solver exports:

```text
final_temperature.csv
```

This file can be visualized using:
- Python
- MATLAB
- ParaView
- GNUPlot

---

# Applications

- Computational Heat Transfer
- HPC Research
- Parallel Scientific Computing
- Numerical PDE Solvers
- GPU Programming
- Engineering Simulations

---

# Future Improvements

- CUDA backend acceleration
- Adaptive mesh refinement
- Implicit solvers
- MPI domain decomposition
- 3D heat equation support
- Real-time visualization

---

# Technologies Used

- C++
- Kokkos
- CMake
- OpenMP
- Numerical Methods
- Parallel Computing

---

# Author

Syed Akram

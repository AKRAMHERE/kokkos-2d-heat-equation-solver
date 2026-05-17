"""
visualize_heat.py
=================
Visualises the output of the 2D Heat Equation Solver (heat2d.cpp).

Reads final_temperature.csv and produces:
  1. Heatmap  — spatial temperature distribution at the final time step
  2. 1D slice — temperature along the x-axis through the grid centre
  3. 3D surface plot

All three panels are saved to a single PNG and shown on screen.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (registers 3d projection)

# ── Load data ─────────────────────────────────────────────────────────────────
CSV_PATH = "final_temperature.csv"

try:
    T = np.loadtxt(CSV_PATH, delimiter=",")
except FileNotFoundError:
    # Fallback: try current directory
    T = np.loadtxt("final_temperature.csv", delimiter=",")

NX, NY = T.shape
print(f"Loaded grid: {NX} × {NY}")
print(f"Temperature range: {T.min():.6f}  →  {T.max():.6f}")

# ── Coordinate axes ────────────────────────────────────────────────────────────
x = np.arange(NX)
y = np.arange(NY)
X, Y = np.meshgrid(x, y, indexing="ij")

# ── Figure layout ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 5))
fig.suptitle("2D Heat Equation — Explicit Finite Difference (Kokkos / OpenMP)",
             fontsize=13, fontweight="bold", y=1.01)

# ─────────────────────────────────────────────────────────────────────────────
#  Panel 1 — Heatmap (pcolormesh)
# ─────────────────────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(1, 3, 1)
im = ax1.pcolormesh(Y, X, T, cmap="inferno", shading="auto")
fig.colorbar(im, ax=ax1, label="Temperature [K]")
ax1.set_title("Temperature Field\n(final time step)")
ax1.set_xlabel("y index")
ax1.set_ylabel("x index")
ax1.set_aspect("equal")

# Mark the original hotspot centre
ax1.plot(NY // 2, NX // 2, "w+", markersize=10, markeredgewidth=2,
         label="initial hotspot")
ax1.legend(fontsize=8, loc="upper right")

# ─────────────────────────────────────────────────────────────────────────────
#  Panel 2 — 1D centre slice
# ─────────────────────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(1, 3, 2)
mid = NX // 2
slice_x = T[mid, :]          # temperature at row = mid (horizontal slice)
slice_y = T[:, mid]          # temperature at col = mid (vertical slice)

ax2.plot(y, slice_x, color="tomato",      lw=2, label=f"horizontal  (i={mid})")
ax2.plot(x, slice_y, color="dodgerblue", lw=2, label=f"vertical    (j={mid})")
ax2.set_title("1D Temperature Slices\nthrough grid centre")
ax2.set_xlabel("index")
ax2.set_ylabel("Temperature [K]")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# Annotate peak
peak_idx = np.argmax(slice_x)
ax2.annotate(f"peak ≈ {slice_x[peak_idx]:.4f}",
             xy=(peak_idx, slice_x[peak_idx]),
             xytext=(peak_idx + 5, slice_x[peak_idx] * 0.8),
             arrowprops=dict(arrowstyle="->", color="black"),
             fontsize=8)

# ─────────────────────────────────────────────────────────────────────────────
#  Panel 3 — 3D surface
# ─────────────────────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(1, 3, 3, projection="3d")
ax3.plot_surface(X, Y, T, cmap="inferno", linewidth=0, antialiased=True,
                 alpha=0.9)
ax3.set_title("3D Temperature Surface")
ax3.set_xlabel("x")
ax3.set_ylabel("y")
ax3.set_zlabel("T [K]")
ax3.view_init(elev=30, azim=-60)

# ── Save ───────────────────────────────────────────────────────────────────────
plt.tight_layout()
out_path = "heat2d_result.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nFigure saved → {out_path}")
plt.close()

# ── Text summary ──────────────────────────────────────────────────────────────
print("\n── Simulation summary ───────────────────────────────")
print(f"  Grid size          : {NX} × {NY}")
print(f"  Max temperature    : {T.max():.6f}")
print(f"  Min temperature    : {T.min():.6f}")
print(f"  Mean temperature   : {T.mean():.6f}")
print(f"  Hotspot centre T   : {T[NX//2, NY//2]:.6f}")

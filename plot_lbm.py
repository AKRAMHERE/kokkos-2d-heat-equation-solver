import matplotlib
# Use 'Agg' backend to save files without a GUI window (Crucial for WSL)
matplotlib.use('Agg') 

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the data from your C++ output
try:
    df = pd.read_csv('velocity_field.csv')
except FileNotFoundError:
    print("Error: velocity_field.csv not found. Did you run the C++ code first?")
    exit()

# 2. Prepare the plot size
plt.figure(figsize=(10, 6))

# 3. Create the Quiver Plot
# We use x, y for positions and vx, vy for arrow directions
plt.quiver(df['x'], df['y'], df['vx'], df['vy'], 
           color='blue', units='xy', scale=0.5)

# 4. Styling
plt.title("LBM Velocity Field - Step 1")
plt.xlabel("X Lattice Points")
plt.ylabel("Y Lattice Points")
plt.grid(alpha=0.2)
plt.gca().set_aspect('equal', adjustable='box')

# 5. Save instead of Show
plt.savefig('my_fluid_plot.png', dpi=300)
print("Success! Open 'my_fluid_plot.png' in your Windows folder to see the result.")

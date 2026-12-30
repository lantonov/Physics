import matplotlib.pyplot as plt
import numpy as np

# Define the range for t
t = np.linspace(-10, 10, 400)

# Solve r^2 = t^2 for both branches.
r_positive = np.abs(t)
r_negative = -np.abs(t)

# Create the plot
plt.figure(figsize=(6, 6))
plt.plot(t, r_positive, label="r = |t|", color="blue")
plt.plot(t, r_negative, label="r = -|t|", color="red")
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.axvline(0, color="black", linewidth=0.8, linestyle="--")
plt.title("Solutions to r² = t²")
plt.xlabel("t")
plt.ylabel("r")
plt.grid(True)
plt.legend()
plt.show()

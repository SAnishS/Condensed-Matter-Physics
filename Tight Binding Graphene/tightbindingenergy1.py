import numpy as np
import matplotlib.pyplot as plt

# Parameters
t = 1.0  # Hopping integral
a = 1.0  # Lattice constant (normalized)

# 1. Define the Brillouin zone grid
kx = np.linspace(-2*np.pi/a, 2*np.pi/a, 100)
ky = np.linspace(-2*np.pi/a, 2*np.pi/a, 100)
KX, KY = np.meshgrid(kx, ky)

# 2. Calculate the energy eigenvalues based on the derivation
# f(k) components
term1 = 3 
term2 = 2 * np.cos(np.sqrt(3) * KX * a)
term3 = 4 * np.cos(np.sqrt(3)/2 * KX * a) * np.cos(1.5 * KY * a)

E = t * np.sqrt(term1 + term2 + term3)

# 3. Plotting
fig = plt.figure(figsize=(12, 5))

# Subplot (a): 3D Surface Plot
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(KX, KY, E, cmap='viridis', alpha=0.8, edgecolor='black', lw=0.2)
ax1.plot_surface(KX, KY, -E, cmap='viridis', alpha=0.8, edgecolor='black', lw=0.2)
ax1.set_title("Energy Spectrum $\epsilon(k)$")
ax1.set_xlabel('$k_x$')
ax1.set_ylabel('$k_y$')
ax1.set_zlabel('$\epsilon$')

# Subplot (b): Contour Plot
ax2 = fig.add_subplot(122)
contour = ax2.contour(KX, KY, E, levels=20, colors='black', linewidths=0.5)
ax2.contourf(KX, KY, E, levels=20, cmap='Greys')
ax2.set_aspect('equal')
ax2.set_title("Contour Plot of Upper Band")
ax2.set_xlabel('$k_x$')
ax2.set_ylabel('$k_y$')

plt.tight_layout()
plt.show()
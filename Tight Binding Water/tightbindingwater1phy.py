import numpy as np
import matplotlib.pyplot as plt

# 1. Hexagonal Parameters (Ice Ih Basal Plane)
a = 2.75  # O-O distance in Angstroms
t = 0.5   # Effective hopping

# Define the 3 nearest neighbors in the hexagonal plane
# These are the vectors that create the "Hexagonal" interference pattern
d_vecs = np.array([
    [1, 0],
    [-0.5, np.sqrt(3)/2],
    [-0.5, -np.sqrt(3)/2]
]) * a

# 2. Sample a much larger reciprocal space to see the "Structure"
k_ext = 5.0  # Go out to 5 inverse Angstroms
k_res = 250
kx = np.linspace(-k_ext, k_ext, k_res)
ky = np.linspace(-k_ext, k_ext, k_res)
KX, KY = np.meshgrid(kx, ky)

# 3. Calculate Energy: E(k) = |sum exp(i k.d)|
# This is the "interference pattern" of the molecules
Energy = np.zeros(KX.shape)

for i in range(k_res):
    for j in range(k_res):
        k_vec = np.array([KX[i,j], KY[i,j]])
        # Explicit sum over neighbors (The Tight Binding Core)
        f_k = np.sum([np.exp(1j * np.dot(k_vec, d)) for d in d_vecs])
        Energy[i,j] = np.abs(f_k) # Magnitude represents the band dispersion

# 4. Visualization
plt.figure(figsize=(10, 8))
contour = plt.contourf(KX, KY, Energy, levels=40, cmap='magma')
plt.colorbar(contour, label='Energy Amplitude')

# Overlay the Hexagonal Brillouin Zone boundaries
theta = np.linspace(0, 2*np.pi, 7)
bz_radius = (4 * np.pi) / (3 * a)
plt.plot(bz_radius * np.cos(theta), bz_radius * np.sin(theta), 
         color='cyan', linestyle='--', lw=2, label='1st BZ')

plt.title("Hexagonal Symmetry in Reciprocal Space (Ice Ih Basal Plane)")
plt.xlabel('$k_x$ ($\AA^{-1}$)')
plt.ylabel('$k_y$ ($\AA^{-1}$)')
plt.gca().set_aspect('equal')
plt.legend()
plt.show()
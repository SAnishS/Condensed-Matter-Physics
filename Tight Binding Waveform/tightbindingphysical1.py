import numpy as np
import matplotlib.pyplot as plt

# Parameters
N = 20          # Number of atoms
a = 1.0         # Distance between atoms
x = np.linspace(0, (N-1)*a, N)

# Define a specific k-mode (e.g., k = pi / 4a)
k = np.pi / (4 * a)

# Atomic orbital (Gaussian approximation for visualization)
def atomic_orbital(r, R_i):
    sigma = 0.2
    return np.exp(-(r - R_i)**2 / (2 * sigma**2))

# Spatial grid for plotting the continuous wavefunction
r_grid = np.linspace(-1, N*a, 500)

# Calculate the LCAO Wavefunction: Psi(r) = sum exp(ikna) * phi(r - na)
psi_r = np.zeros_like(r_grid, dtype=complex)
for n in range(N):
    phase = np.exp(1j * k * n * a)
    psi_r += phase * atomic_orbital(r_grid, n * a)

# Plotting
plt.figure(figsize=(12, 6))

# Plot Real part of Wavefunction (Blue)
plt.subplot(2, 1, 1)
plt.plot(r_grid, psi_r.real, label='Re[$\Psi(r)$]', color='blue')
plt.scatter(x, np.zeros_like(x), color='black', label='Atoms')
plt.title(f"Wavefunction in Physical Space (k = {k:.2f})")
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.3)
plt.legend()

# Plot Probability Density |Psi|^2 (Red)
plt.subplot(2, 1, 2)
prob_density = np.abs(psi_r)**2
plt.fill_between(r_grid, prob_density, color='red', alpha=0.3, label='$|\Psi(r)|^2$')
plt.plot(r_grid, prob_density, color='red')
plt.scatter(x, np.zeros_like(x), color='black')
plt.xlabel("Position $x$")
plt.ylabel("Probability Density")
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.show()
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Slater-Koster Parameters (eV) ---
Es, Ep = -15.0, -5.0
Vss, Vsp = -0.5, 0.8
Vpp_sig, Vpp_pi = 1.2, -0.3

# Tetrahedral Neighbors for Ice Ih (Tetrahedral symmetry)
a = 1.0 # Lattice constant
neighbors = a * np.array([
    [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]
]) / np.sqrt(3)

def get_hopping_matrix(d):
    """Rigorous construction of the 4x4 Slater-Koster matrix"""
    dist = np.linalg.norm(d)
    l, m, n = d / dist # Direction cosines
    
    T = np.zeros((4, 4))
    # s-s and s-p hopping
    T[0, 0] = Vss
    T[0, 1:] = Vsp * np.array([l, m, n])
    T[1:, 0] = -T[0, 1:] # Parity of sp overlap
    
    # p-p hopping (Explicit Slater-Koster block)
    T[1, 1] = l**2 * Vpp_sig + (1 - l**2) * Vpp_pi
    T[2, 2] = m**2 * Vpp_sig + (1 - l**2) * Vpp_pi
    T[3, 3] = n**2 * Vpp_sig + (1 - l**2) * Vpp_pi
    T[1, 2] = T[2, 1] = l*m*(Vpp_sig - Vpp_pi)
    T[1, 3] = T[3, 1] = l*n*(Vpp_sig - Vpp_pi)
    T[2, 3] = T[3, 2] = m*n*(Vpp_sig - Vpp_pi)
    return T

# --- 2. Solve in 'Big Space' (3 Brillouin Zones) ---
k_limit = 3.0 * np.pi / a  # 3 BZ range
k_samp = 200 # Higher resolution for larger space
k_vals = np.linspace(-k_limit, k_limit, k_samp)
KX, KY = np.meshgrid(k_vals, k_vals)

# Arrays for selected bands (Lower and Upper valence bands)
E_lower = np.zeros(KX.shape)
E_upper = np.zeros(KX.shape)

print(f"Sampling {k_samp}x{k_samp} k-points across 3 Brillouin zones...")

for i in range(k_samp):
    for j in range(k_samp):
        # Sample a 2D slice of the 3D space (kz = 0)
        k_vec = np.array([KX[i,j], KY[i,j], 0])
        H = np.diag([Es, Ep, Ep, Ep]).astype(complex)
        
        # Build full periodic Hamiltonian: H(k) = sum T * exp(ik.d)
        for d in neighbors:
            T = get_hopping_matrix(d)
            H += T * np.exp(1j * np.dot(k_vec, d))
        
        # Exact numerical solution
        vals = np.linalg.eigvalsh(H)
        # Store two representative bands (e.g., 2nd and 4th)
        E_lower[i, j] = vals[1]
        E_upper[i, j] = vals[3]

# --- 3. Visualization ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)

# Define standard Brillouin Zone boundary (for reference)
bz_edge = np.pi / a
bz_box = np.array([[-bz_edge, -bz_edge], [bz_edge, -bz_edge], [bz_edge, bz_edge], [-bz_edge, bz_edge], [-bz_edge, -bz_edge]])

# Plot 1: Lower Band Contour (Showing periodicty)
cf1 = ax1.contourf(KX, KY, E_lower, levels=30, cmap='inferno')
fig.colorbar(cf1, ax=ax1, label='Energy (eV)')
ax1.plot(bz_box[:, 0], bz_box[:, 1], color='white', lw=1.5, linestyle='--', label='1st BZ')
ax1.set_title("Lower Valence Band in 'Big Space' (3 BZs)")
ax1.set_xlabel('$k_x$ ($\AA^{-1}$)')
ax1.set_ylabel('$k_y$ ($\AA^{-1}$)')
ax1.set_aspect('equal')
ax1.legend(loc='upper right')

# Plot 2: Upper Band Contour (Showing different symmetry)
cf2 = ax2.contourf(KX, KY, E_upper, levels=30, cmap='viridis')
fig.colorbar(cf2, ax=ax2, label='Energy (eV)')
ax2.plot(bz_box[:, 0], bz_box[:, 1], color='white', lw=1.5, linestyle='--')
ax2.set_title("Upper Valence Band in 'Big Space' (3 BZs)")
ax2.set_xlabel('$k_x$ ($\AA^{-1}$)')
ax2.set_aspect('equal')

plt.suptitle("Periodic Band Structure of 3D Ice-like Crystal (Slater-Koster 4x4)")
plt.tight_layout()
plt.show()
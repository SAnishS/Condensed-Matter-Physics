import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

def solve_hubbard_4site():
    sites = [0, 1, 2, 3]
    # Basis for spin-up (6 combinations) and spin-down (6 combinations)
    up_configs = list(combinations(sites, 2))
    down_configs = list(combinations(sites, 2))
    
    # Total many-body basis: 36 states
    basis = [(up, down) for up in up_configs for down in down_configs]
    dim = len(basis)
    
    t = 1.0  # Hopping amplitude
    U_values = np.linspace(0, 20, 50)
    gs_energies = []
    double_occ_list = []

    for U in U_values:
        H = np.zeros((dim, dim))
        for i, (up_i, down_i) in enumerate(basis):
            # 1. On-site Interaction (Potential Energy)
            occ_count = len(set(up_i) & set(down_i))
            H[i, i] += U * occ_count
            
            # 2. Hopping (Kinetic Energy)
            for j, (up_j, down_j) in enumerate(basis):
                if i == j: continue
                
                # Check for spin-up hopping (one site difference)
                diff_up = set(up_i) ^ set(up_j) # Symmetric difference
                if len(diff_up) == 2 and down_i == down_j:
                    # Check if they are nearest neighbors
                    u1, u2 = list(diff_up)
                    if abs(u1 - u2) == 1 or abs(u1 - u2) == 3: # PBC included
                        H[i, j] -= t
                
                # Check for spin-down hopping
                diff_down = set(down_i) ^ set(down_j)
                if len(diff_down) == 2 and up_i == up_j:
                    d1, d2 = list(diff_down)
                    if abs(d1 - d2) == 1 or abs(d1 - d2) == 3:
                        H[i, j] -= t

        # Diagonalize
        eigenvalues, eigenvectors = np.linalg.eigh(H)
        gs_energy = eigenvalues[0]
        gs_state = eigenvectors[:, 0]
        
        # Calculate Double Occupancy: sum over basis of (occ_count * |coeff|^2)
        d_occ = 0
        for idx, (up, down) in enumerate(basis):
            occ_count = len(set(up) & set(down))
            d_occ += (occ_count / 4.0) * (gs_state[idx]**2)
            
        gs_energies.append(gs_energy)
        double_occ_list.append(d_occ)

    return U_values, gs_energies, double_occ_list

# Generate and Plot
U_vals, energies, docc = solve_hubbard_4site()

fig, ax1 = plt.subplots(figsize=(8, 5))

color = 'tab:blue'
ax1.set_xlabel('Interaction Strength $U/t$')
ax1.set_ylabel('Ground State Energy $E_0$', color=color)
ax1.plot(U_vals, energies, color=color, lw=2)
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Avg Double Occupancy per site', color=color)
ax2.plot(U_vals, docc, color=color, linestyle='--', lw=2)
ax2.tick_params(axis='y', labelcolor=color)

plt.title("4-Site Hubbard Model: The Mott Transition")
plt.grid(True, alpha=0.3)
plt.show()

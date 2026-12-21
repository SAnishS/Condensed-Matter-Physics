import sympy as sp

# ----------------------------------------------------------------------
# USER INPUT
# ----------------------------------------------------------------------
PARTICLE = 1     # 0 = bosonic, 1 = fermionic
N_POINT = 6      # must be an even integer (2n)
# ----------------------------------------------------------------------

# 1. Generate perfect matchings recursively
def matchings(pts):
    if not pts: yield []; return
    for i, p in enumerate(pts[1:], 1):
        for m in matchings(pts[1:i] + pts[i+1:]):
            yield [(pts[0], p)] + m

# 2. Build matrix of two-point functions
G = sp.Function("G")
x = sp.symbols(f"x_1:{N_POINT + 1}")
A = sp.zeros(N_POINT, N_POINT)
for i in range(N_POINT):
    for j in range(i + 1, N_POINT):
        A[i, j] = G(x[i] - x[j])
        A[j, i] = A[i, j] if PARTICLE == 0 else -A[i, j]

# 3. Compute Wick's expansion (Hafnian for bosons, Pfaffian for fermions)
total = 0
for m in matchings(list(range(N_POINT))):
    term = sp.prod(A[i, j] for i, j in m)
    if PARTICLE == 1:
        cross = sum(1 for idx, (a, b) in enumerate(m) for c, d in m[idx+1:] if a < c < b < d or c < a < d < b)
        term *= (-1)**cross
    total += term

# 4. Display matrix and result
kind = "Bosonic" if PARTICLE == 0 else "Fermionic"
print(f"\n{N_POINT}-point function for {kind} fields\n\nMatrix A:")
sp.pprint(A, use_unicode=True)

print(f"\nWick's Expansion ({sp.factorial2(N_POINT - 1)} terms):")
sp.pprint(total, use_unicode=True)
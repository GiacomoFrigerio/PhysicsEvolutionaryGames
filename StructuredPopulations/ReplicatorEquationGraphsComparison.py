# Single-cell Colab code: equilibrium cooperation vs temptation b (BD/DB/IM) + save as PDF

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ohtsuki_nowak_B(A: np.ndarray, k: int, rule: str) -> np.ndarray:
    """
    Ohtsuki–Nowak weak-selection correction matrix B for k-regular graphs.

    BD/PC: b_ij = (a_ii + a_ij - a_ji - a_jj)/(k-2)
    DB:    b_ij = ((k+1)a_ii + a_ij - a_ji - (k+1)a_jj)/((k+1)(k-2))
    IM:    b_ij = ((k+3)a_ii + 3a_ij - 3a_ji - (k+3)a_jj)/((k+3)(k-2))
    """
    if k <= 2:
        raise ValueError("k must be > 2 (division by k-2).")
    A = np.asarray(A, dtype=float)
    if A.shape != (2, 2):
        raise ValueError("Only 2x2 games supported.")

    rule = rule.upper()
    if rule in ("BD", "PC"):
        alpha, beta = 1.0, 1.0
        denom = (k - 2)
    elif rule == "DB":
        alpha, beta = (k + 1), 1.0
        denom = (k + 1) * (k - 2)
    elif rule == "IM":
        alpha, beta = (k + 3), 3.0
        denom = (k + 3) * (k - 2)
    else:
        raise ValueError("rule must be one of: 'BD', 'PC', 'DB', 'IM'.")

    B = np.zeros_like(A)
    for i in range(2):
        for j in range(2):
            B[i, j] = (alpha * A[i, i] + beta * A[i, j] - beta * A[j, i] - alpha * A[j, j]) / denom
    return B

def replicator_1d(t, x, A_eff):
    x = float(np.clip(x, 0.0, 1.0))
    p = np.array([x, 1.0 - x])
    pi_C = A_eff[0] @ p
    pi_D = A_eff[1] @ p
    return x * (1.0 - x) * (pi_C - pi_D)

def equilibrium_x(A_eff, x0=0.5, tmax=1200.0, npts=2500):
    sol = solve_ivp(
        fun=lambda t, y: replicator_1d(t, y[0], A_eff),
        t_span=(0.0, tmax),
        y0=[x0],
        dense_output=True,
        rtol=1e-9,
        atol=1e-12
    )
    t = np.linspace(0.0, tmax, npts)
    x = sol.sol(t)[0]
    return float(np.clip(x[-1], 0.0, 1.0))

# -----------------------------
# Parameters (edit freely)
# -----------------------------
k = 4
b_values = np.linspace(1.0, 2.0, 21)  # 21 values from 1 to 2
x0 = 0.5
tmax = 1200.0

# Weak PD payoff: A = [[1,0],[b,0]]
R, S, P = 1.0, 0.0, 0.0

rules = ["BD", "DB", "IM"]
xstar = {rule: np.zeros_like(b_values) for rule in rules}

# -----------------------------
# Scan b
# -----------------------------
for idx, b in enumerate(b_values):
    A = np.array([[R, S],
                  [b, P]], dtype=float)
    for rule in rules:
        A_eff = A + ohtsuki_nowak_B(A, k, rule)
        xstar[rule][idx] = equilibrium_x(A_eff, x0=x0, tmax=tmax)

# -----------------------------
# Plot + save PDF
# -----------------------------
out_pdf = "equilibrium_cooperation_vs_b.pdf"

plt.figure(figsize=(7.5, 4.5))
for rule in rules:
    plt.plot(b_values, xstar[rule], "o-", label=rule)

plt.xlabel("Temptation $b$")
plt.ylabel("Equilibrium cooperation $x_C^*$")
plt.title(f"Equilibrium cooperation vs temptation (weak PD), $k={k}$\nOhtsuki–Nowak weak-selection replicator on graphs")
plt.ylim(-0.02, 1.02)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out_pdf, format="pdf")
plt.show()

print("Saved:", out_pdf)

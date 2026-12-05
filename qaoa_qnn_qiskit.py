# ============================================================
# QAOA-OPTIMIZED QNN IN QISKIT (small synthetic dataset)
#   - 4-qubit QNN, trained by (a) Adam-style gradient descent using the
#     parameter-shift rule, and (b) a QAOA-based discretized parameter search
#   - Everything quantum is built with Qiskit circuits + Statevector simulation
# ============================================================
# Usage:  python qaoa_qnn_qiskit.py [--seed 42] [--outdir results]

import argparse
import itertools
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Statevector, SparsePauliOp

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

parser = argparse.ArgumentParser(description="QAOA vs Adam training of a 4-qubit QNN (Qiskit)")
parser.add_argument("--seed", type=int, default=42, help="random seed (data, split, sampling)")
parser.add_argument("--outdir", default="results", help="folder for figures")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)

SEED = args.seed
rng = np.random.default_rng(SEED)

# ------------------------------------------------------------
# 1. DATA
# ------------------------------------------------------------
X, y = make_classification(n_samples=120, n_features=4, n_informative=4,
                           n_redundant=0, n_classes=2, class_sep=1.5,
                           random_state=SEED)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train) * np.pi / 2
X_test = scaler.transform(X_test) * np.pi / 2
print("Train:", X_train.shape, "Test:", X_test.shape)

# ------------------------------------------------------------
# 2. QNN (Qiskit circuit, 4 qubits)
# ------------------------------------------------------------
N_QUBITS = 4
x_par = ParameterVector("x", N_QUBITS)
t_par = ParameterVector("t", N_QUBITS)

qnn = QuantumCircuit(N_QUBITS)
for i in range(N_QUBITS):
    qnn.ry(x_par[i], i)          # data encoding
for i in range(N_QUBITS):
    qnn.ry(t_par[i], i)          # trainable layer
# Entanglement: CNOTs point TOWARD qubit 0 so <Z0> depends on every qubit.
# (CNOT(0,1) with qubit 0 as control would leave <Z0> untouched.)
for i in range(N_QUBITS - 1, 0, -1):
    qnn.cx(i, i - 1)
# Qiskit is little-endian: qubit 0 is the rightmost Pauli character
Z0 = SparsePauliOp("I" * (N_QUBITS - 1) + "Z")


def qnn_prob(x, theta):
    bound = qnn.assign_parameters(np.concatenate([x, theta]))
    z = Statevector(bound).expectation_value(Z0).real
    return (z + 1.0) / 2.0


def qnn_probs(X, theta):
    return np.array([qnn_prob(x, theta) for x in X])


def bce(probs, y):
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def loss(X, y, theta):
    return bce(qnn_probs(X, theta), y)


def evaluate(X, y, theta):
    probs = qnn_probs(X, theta)
    labels = (probs >= 0.5).astype(int)
    return accuracy_score(y, labels), f1_score(y, labels), labels

# ------------------------------------------------------------
# 3. BASELINE: Adam with parameter-shift gradients
# ------------------------------------------------------------
print("\n=== QNN + Adam (parameter-shift) ===")


def param_shift_grad(X, y, theta):
    # d<Z>/dtheta_k = [f(theta+pi/2) - f(theta-pi/2)] / 2 (RY gates)
    probs = qnn_probs(X, theta)
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    dL_dp = (-(y / p) + (1 - y) / (1 - p)) / len(y)
    grad = np.zeros_like(theta)
    for k in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[k] += np.pi / 2
        tm[k] -= np.pi / 2
        dp = (qnn_probs(X, tp) - qnn_probs(X, tm)) / 2.0  # dp/dtheta, p=(z+1)/2
        grad[k] = np.sum(dL_dp * dp)
    return grad


adam_theta = np.zeros(N_QUBITS)
m = np.zeros(N_QUBITS); v = np.zeros(N_QUBITS)
lr, b1, b2, eps = 0.08, 0.9, 0.999, 1e-8
ADAM_EPOCHS = 15
adam_hist = []
for ep in range(1, ADAM_EPOCHS + 1):
    g = param_shift_grad(X_train, y_train, adam_theta)
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g ** 2
    mh, vh = m / (1 - b1 ** ep), v / (1 - b2 ** ep)
    adam_theta = adam_theta - lr * mh / (np.sqrt(vh) + eps)
    L = loss(X_train, y_train, adam_theta)
    adam_hist.append(L)
    print(f"Epoch {ep:02d}/{ADAM_EPOCHS} | Loss = {L:.4f}")

adam_acc, adam_f1, adam_labels = evaluate(X_test, y_test, adam_theta)
print(f"Adam  test acc={adam_acc:.4f}  f1={adam_f1:.4f}")

# ------------------------------------------------------------
# 4. QAOA PARAMETER SEARCH (Qiskit)
# ------------------------------------------------------------
print("\n=== QNN + QAOA candidate search ===")
OFFSETS = np.array([-1.0, 0.0, 1.0])             # 3 choices per parameter
N_CAND = 3 ** N_QUBITS                           # 81 candidates
Q = int(np.ceil(np.log2(N_CAND)))                # 7 QAOA qubits
DIM = 2 ** Q                                     # 128 basis states
print(f"QNN params={N_QUBITS}  candidates={N_CAND}  QAOA qubits={Q}")

candidate_vectors = np.array(list(itertools.product(OFFSETS, repeat=N_QUBITS)))


def qaoa_distribution(norm_costs, gamma, beta):
    """p=1 QAOA: |+>^n -> exp(-i*gamma*H_C) -> exp(-i*beta*sum X)."""
    # Basis states 81..127 are invalid: give them the maximum cost (1.0)
    full_cost = np.ones(DIM)
    full_cost[:N_CAND] = norm_costs
    qc = QuantumCircuit(Q)
    qc.h(range(Q))
    qc.append(DiagonalGate(list(np.exp(-1j * gamma * full_cost))), range(Q))
    for w in range(Q):
        qc.rx(2 * beta, w)
    probs = Statevector(qc).probabilities()      # index = integer of bitstring
    p = probs[:N_CAND]
    return p / p.sum()


def qaoa_select(costs):
    norm = costs - costs.min()
    if norm.max() > 0:
        norm = norm / norm.max()
    best = (np.inf, None, None, None)
    for gamma in np.linspace(0.1, 6.0, 8):
        for beta in np.linspace(0.1, 1.5, 8):
            p = qaoa_distribution(norm, gamma, beta)
            exp_cost = float(np.dot(p, norm))
            if exp_cost < best[0]:
                best = (exp_cost, p, gamma, beta)
    return best[1], best[2], best[3]


qaoa_theta = np.zeros(N_QUBITS)
QAOA_STEPS, BATCH, N_SAMPLES = 8, 16, 32
radius = 1.0
qaoa_hist = []
for step in range(QAOA_STEPS):
    idx = rng.choice(len(X_train), BATCH, replace=False)
    Xb, yb = X_train[idx], y_train[idx]

    # classical oracle construction: loss of every candidate on the batch
    costs = np.array([loss(Xb, yb, qaoa_theta + radius * c)
                      for c in candidate_vectors])

    probs, gamma, beta = qaoa_select(costs)

    # measure the QAOA state; keep the sampled candidate with lowest loss
    samples = rng.choice(N_CAND, size=N_SAMPLES, p=probs)
    chosen = int(samples[np.argmin(costs[samples])])

    # accept only if it does not worsen the batch loss vs. staying put
    stay_cost = loss(Xb, yb, qaoa_theta)
    if costs[chosen] <= stay_cost:
        qaoa_theta = qaoa_theta + radius * candidate_vectors[chosen]

    L = loss(X_train, y_train, qaoa_theta)
    qaoa_hist.append(L)
    print(f"QAOA step {step+1:02d}/{QAOA_STEPS} | Loss = {L:.4f} | "
          f"radius = {radius:.3f} | gamma={gamma:.2f} beta={beta:.2f} | "
          f"P(best sampled)={probs[chosen]:.3f}")
    radius *= 0.75

qaoa_acc, qaoa_f1, qaoa_labels = evaluate(X_test, y_test, qaoa_theta)
print(f"QAOA  test acc={qaoa_acc:.4f}  f1={qaoa_f1:.4f}")

# ------------------------------------------------------------
# 5. COMPARISON + PLOT
# ------------------------------------------------------------
print("\n=== FINAL COMPARISON ===")
print(f"{'Method':<10}{'Accuracy':<12}{'F1':<10}")
print(f"{'Adam':<10}{adam_acc:<12.4f}{adam_f1:<10.4f}")
print(f"{'QAOA':<10}{qaoa_acc:<12.4f}{qaoa_f1:<10.4f}")
print("\nAdam theta:", np.round(adam_theta, 4))
print("QAOA theta:", np.round(qaoa_theta, 4))
print("\nQAOA classification report:")
print(classification_report(y_test, qaoa_labels, zero_division=0))

plt.figure(figsize=(7, 4.5))
plt.plot(range(1, len(adam_hist) + 1), adam_hist, "o-", label="Adam")
plt.plot(range(1, len(qaoa_hist) + 1), qaoa_hist, "s-", label="QAOA")
plt.xlabel("Optimization step"); plt.ylabel("Train loss (BCE)")
plt.title("QNN training: Adam vs QAOA (Qiskit)")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "qiskit_training_curves.png"), dpi=150)

# draw the QNN circuit and one QAOA circuit
qnn.draw("mpl", filename=os.path.join(args.outdir, "qnn_circuit.png"))
print(f"\nSaved figures to {args.outdir}/")

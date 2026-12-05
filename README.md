# QAOA-Optimized Quantum Neural Network (Qiskit)

A 4-qubit Quantum Neural Network (QNN) for binary classification, trained two ways on the
same data, circuit and loss:

1. **Adam** with parameter-shift gradients (baseline)
2. **QAOA-based parameter search** (proposed): each update discretizes the 4 parameters into
   3 choices each (81 candidates, 7 QAOA qubits), loads the candidate losses into a diagonal
   cost oracle, runs a p = 1 QAOA circuit, samples candidates and keeps the best one.

Everything quantum is built with Qiskit circuits and exact `Statevector` simulation.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python qaoa_qnn_qiskit.py                 # single run, seed 42 -> results/
python qaoa_qnn_qiskit.py --seed 3        # another seed
python run_seeds.py                       # seeds 42,1,2,3,4,5 -> mean +/- std
```

## Files

| File | Purpose |
|---|---|
| `qaoa_qnn_qiskit.py` | Data, QNN, Adam baseline, QAOA optimizer, comparison, plots |
| `run_seeds.py` | Runs the script over several seeds and prints mean +/- std |
| `results/` | Figures from the seed-42 run (loss curves, QNN circuit) |

## Results (30 test samples per run, noiseless simulation)

| Seed 42 | Accuracy | F1 |
|---|---|---|
| Adam | 0.800 | 0.800 |
| QAOA | 0.733 | 0.714 |

Over six seeds (42, 1, 2, 3, 4, 5): Adam 63.9 +/- 14.7 % and QAOA 64.4 +/- 14.4 % accuracy;
each optimizer wins on 3 of 6 seeds. The difference is far smaller than the run-to-run spread.

## Notes and limitations

- The cost oracle is computed **classically** (the QNN loss of every candidate is evaluated and
  loaded into the QAOA circuit as a diagonal gate). This is not the fully coherent AC-QAOA
  protocol of Liao et al. (2024), and no quantum advantage is claimed.
- CNOTs point toward qubit 0 so that the measured `<Z0>` depends on all four features.
  With `CNOT(i, i+1)` qubit 0 is always a control and only feature 0 reaches the output.
- The 47 unused basis states of the 7-qubit register (81 to 127) get the maximum cost.
- Results are noisy: small test sets and few seeds. Use `run_seeds.py` with more seeds before
  drawing conclusions.

## References

- Liao, Hsieh, Ferrie. *Quantum optimization for training quantum neural networks.* Quantum Machine Intelligence, 2024.
- Farhi, Goldstone, Gutmann. *A Quantum Approximate Optimization Algorithm.* arXiv:1411.4028, 2014.
- Javadi-Abhari et al. *Quantum computing with Qiskit.* arXiv:2405.08810, 2024.

# CA-OPADMM — code for "Change-Aware Online Proximal ADMM for Tracking Abruptly Changing Graphs from Streaming Smooth Signals"

This code accompanies a follow-up to: H. Chahuara and G. Mateos,
"Online Proximal ADMM for Graph Learning from Streaming Smooth Signals,"
ICASSP 2025, DOI: 10.1109/ICASSP49660.2025.10888136.

Requirements: Python 3.9+, NumPy, Matplotlib. No other dependencies.

Files

- `gl.py`: graph generators, smooth-signal model, the batch PADMM reference solver, online PG, online DPG, OPADMM and the proposed CA-OPADMM (`CAOPADMM` class), and the metrics.
- `experiments.py`: all experiments in the paper. Run `TRIALS=10 python experiments.py main q sens struct`. Results are written to `results/*.pkl`. The full run takes about 1 hour on 2 CPU cores.
- `figures.py`: reads `results/` and writes `figs/*.png` and `results/summary.json`, which hold every number quoted in the paper's tables.

Default settings for CA-OPADMM are `gamma_min=2e-3`, `eta=0.05`, `h=6`, `eps=0.1`, `burn=200` and `calib=200`, with reseeding enabled.

Minimal usage:

```python
import numpy as np
from gl import *
n = 100; E = Edges(n); rng = np.random.default_rng(0)
W = ensure_connected(pref_attach(n, rng), rng)
X = smooth_signals(W, 1000, rng)
alg = CAOPADMM(E, rho=0.01, alpha=30, beta=0.03)
for k in range(X.shape[1]):
    w = alg.step(E.z(X[:, k]), X[:, k])   # current edge-weight estimate
print(alg.alarms)                          # detected change times
```

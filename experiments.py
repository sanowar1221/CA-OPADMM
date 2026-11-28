"""All experiments for the paper. Writes results/*.npz|json, consumed by figures.py."""
import numpy as np, itertools, json, os, sys, time
from multiprocessing import Pool
from gl import *

n = 100
E = Edges(n)
SEG = 1000
CFG = {'RGG': (lambda r: rgg_gaussian(n, r), 1.0, 0.03),
       'ER': (lambda r: erdos_renyi(n, r), 30.0, 0.1),
       'PA': (lambda r: pref_attach(n, r), 30.0, 0.03)}
RHO, MU_PG, C_DPG, GMIN = 0.01, 0.005, 1.9, 2e-3
T = int(os.environ.get('TRIALS', 10))
os.makedirs('results', exist_ok=True)


def make_stream(gen, rng, S, q):
    Ws = [ensure_connected(gen(rng), rng)]
    for _ in range(S - 1):
        Ws.append(perturb(Ws[-1], q, rng))
    Xs = [smooth_signals(W, SEG, rng) for W in Ws]
    return Ws, Xs


def run_algs(algs, X, Ws, whs):
    p = X.shape[1]
    out = {}
    for name, al in algs.items():
        err = np.zeros(p)
        f = np.zeros(p // 50)
        t0 = time.process_time()
        for k in range(p):
            al.step(E.z(X[:, k]), X[:, k])
            wh = whs[k // SEG]
            err[k] = np.linalg.norm(al.w - wh) / np.linalg.norm(wh)
            if k % 50 == 49:
                f[k // 50] = fscore(al.w, E.vec(Ws[k // SEG]))
        out[name] = dict(err=err, f=f, alarms=list(getattr(al, 'alarms', [])),
                         cpu=time.process_time() - t0,
                         trace=np.array(getattr(al, 'trace', [])))
    return out


# ------------------------------------------------ Exp 1/2: stationary + dynamic, all methods
def trial_main(args):
    model, dynamic, seed = args
    gen, a, b = CFG[model]
    rng = np.random.default_rng(10_000 * dynamic + 100 * list(CFG).index(model) + seed)
    S = 3 if dynamic else 2
    if not dynamic:
        W = ensure_connected(gen(rng), rng)
        Ws = [W] * S
        X = smooth_signals(W, SEG * S, rng)
        whs = [batch_solve(E, E.z(X), a, b, iters=40000)] * S
    else:
        Ws, Xs = make_stream(gen, rng, S, 0.3)
        X = np.hstack(Xs)
        whs = [batch_solve(E, E.z(Xi), a, b, iters=40000) for Xi in Xs]
    g = GMIN if dynamic else None
    algs = {'Online PG': Averaged(OnlinePG(E, a, b, MU_PG), g),
            'Online DPG': Averaged(OnlineDPG(E, a, b, C_DPG), g),
            'OPADMM': OPADMM(E, RHO, a, b, gamma=g),
            'CA-OPADMM': CAOPADMM(E, RHO, a, b, gamma_min=GMIN if dynamic else 0.0)}
    res = run_algs(algs, X, Ws, whs)
    if dynamic:  # oracle: restart the averaging exactly at the true change points
        al = OracleOPADMM(E, RHO, a, b, GMIN, [SEG * s for s in range(1, S)])
        res.update(run_algs({'Oracle restart': al}, X, Ws, whs))
    return (model, dynamic, seed), res


class OracleOPADMM(OPADMM):
    def __init__(self, E, rho, a, b, gmin, cps):
        super().__init__(E, rho, a, b, gamma=gmin)
        self.cps, self.kc = set(cps), 0

    def step(self, z, x=None):
        self.k += 1
        if self.k - 1 in self.cps:
            self.kc = self.k - 1
        g = max(self.gamma, 1.0 / (self.k - self.kc))
        self.zbar = (1 - g) * self.zbar + g * z
        return self.st.step(self.zbar)


# ------------------------------------------------ Exp 3: change magnitude sweep
QS = [0.05, 0.1, 0.2, 0.3, 0.5]


def trial_q(args):
    model, q, seed = args
    gen, a, b = CFG[model]
    rng = np.random.default_rng(20_000 + 1000 * QS.index(q) + 100 * list(CFG).index(model) + seed)
    Ws, Xs = make_stream(gen, rng, 3, q)
    X = np.hstack(Xs)
    whs = [batch_solve(E, E.z(Xi), a, b, iters=40000) for Xi in Xs]
    res = run_algs({'OPADMM': OPADMM(E, RHO, a, b, gamma=GMIN),
                    'CA-OPADMM': CAOPADMM(E, RHO, a, b, gamma_min=GMIN)}, X, Ws, whs)
    for r in res.values():
        r.pop('trace')
    return (model, q, seed), res


# ------------------------------------------------ Exp 4: detector sensitivity (h, eta)
HS, ETAS = [4, 6, 8, 10], [0.02, 0.05, 0.1]


def trial_sens(args):
    model, seed = args
    gen, a, b = CFG[model]
    rng = np.random.default_rng(30_000 + 100 * list(CFG).index(model) + seed)
    # stationary stream (false alarms) then a 3-segment q=0.2 stream (detections)
    W = ensure_connected(gen(rng), rng)
    Xs_stat = smooth_signals(W, 5000, rng)
    Ws, Xs = make_stream(gen, rng, 3, 0.2)
    Xd = np.hstack(Xs)
    out = {}
    for h, eta in itertools.product(HS, ETAS):
        al = CAOPADMM(E, RHO, a, b, h=h, eta=eta)
        for k in range(Xs_stat.shape[1]):
            al.step(E.z(Xs_stat[:, k]), Xs_stat[:, k])
        fa = len(al.alarms)
        al = CAOPADMM(E, RHO, a, b, h=h, eta=eta)
        for k in range(Xd.shape[1]):
            al.step(E.z(Xd[:, k]), Xd[:, k])
        out[(h, eta)] = dict(fa=fa, alarms=al.alarms)
    return (model, seed), out


# ------------------------------------------------ Exp 5: structured graphs
STRUCT = {'Grid 10x10': lambda r: grid2d(10, r), 'Ring of cliques': lambda r: ring_of_cliques(10, 10, r)}


def trial_struct(args):
    model, seed, a, b = args
    rng = np.random.default_rng(40_000 + 100 * list(STRUCT).index(model) + seed)
    Ws, Xs = make_stream(STRUCT[model], rng, 3, 0.2)
    X = np.hstack(Xs)
    whs = [batch_solve(E, E.z(Xi), a, b, iters=40000) for Xi in Xs]
    res = run_algs({'Online PG': Averaged(OnlinePG(E, a, b, MU_PG), GMIN),
                    'Online DPG': Averaged(OnlineDPG(E, a, b, C_DPG), GMIN),
                    'OPADMM': OPADMM(E, RHO, a, b, gamma=GMIN),
                    'CA-OPADMM': CAOPADMM(E, RHO, a, b, gamma_min=GMIN)}, X, Ws, whs)
    for r in res.values():
        r.pop('trace')
    return (model, seed), res


def tune_struct():
    """Pick (alpha, beta) for the structured graphs by batch F-score on a held-out draw."""
    best = {}
    for model, gen in STRUCT.items():
        rng = np.random.default_rng(99)
        W = ensure_connected(gen(rng), rng)
        z = E.z(smooth_signals(W, SEG, rng))
        cand = []
        for a, b in itertools.product([1, 3, 10, 30], [0.01, 0.03, 0.1]):
            cand.append((fscore(batch_solve(E, z, a, b, iters=8000), E.vec(W)), a, b))
        cand.sort(reverse=True)
        best[model] = cand[0]
    return best


if __name__ == '__main__':
    import pickle
    which = sys.argv[1:]
    with Pool(2) as pool:
        if 'main' in which:
            jobs = list(itertools.product(CFG, [0, 1], range(T)))
            res = dict(pool.map(trial_main, jobs))
            pickle.dump(res, open('results/main.pkl', 'wb'))
        if 'q' in which:
            jobs = list(itertools.product(CFG, QS, range(T)))
            res = dict(pool.map(trial_q, jobs))
            pickle.dump(res, open('results/q.pkl', 'wb'))
        if 'sens' in which:
            jobs = list(itertools.product(CFG, range(T)))
            res = dict(pool.map(trial_sens, jobs))
            pickle.dump(res, open('results/sens.pkl', 'wb'))
        if 'struct' in which:
            best = tune_struct()
            print('struct hyperparams', best)
            jobs = [(m, s, best[m][1], best[m][2]) for m in STRUCT for s in range(T)]
            res = dict(pool.map(trial_struct, jobs))
            pickle.dump((best, res), open('results/struct.pkl', 'wb'))

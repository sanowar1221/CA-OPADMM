"""Online graph learning from streaming smooth signals.

Implements: batch PADMM (reference solver), OPADMM (Chahuara & Mateos, ICASSP'25),
online proximal gradient (PG), online dual proximal gradient (DPG), and the proposed
change-aware OPADMM (CA-OPADMM) with a CUSUM-driven forgetting-factor reset.
"""
import numpy as np


# ---------------------------------------------------------------- graph utilities
class Edges:
    """Upper-triangular edge indexing and the degree operator S (n x r)."""

    def __init__(self, n):
        self.n = n
        self.I, self.J = np.triu_indices(n, k=1)
        self.r = len(self.I)
        self.S2 = 2.0 * (n - 1)  # ||S||_2^2

    def S(self, w):
        return np.bincount(self.I, w, self.n) + np.bincount(self.J, w, self.n)

    def St(self, y):
        return y[self.I] + y[self.J]

    def z(self, x):
        """Vectorised squared pairwise differences of one signal (or row-avg of many)."""
        if x.ndim == 1:
            return (x[self.I] - x[self.J]) ** 2
        return np.mean((x[self.I, :] - x[self.J, :]) ** 2, axis=1)

    def vec(self, W):
        return W[self.I, self.J]

    def mat(self, w):
        W = np.zeros((self.n, self.n))
        W[self.I, self.J] = w
        return W + W.T


def laplacian(W):
    return np.diag(W.sum(1)) - W


def rgg_gaussian(n, rng, thr=0.8, scale=0.2):
    """Random geometric graph with Gaussian kernel weights (Kalofolias/Dong style)."""
    P = rng.random((n, 2))
    D2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    W = np.exp(-D2 / (2 * scale ** 2))
    W[W < thr] = 0
    np.fill_diagonal(W, 0)
    return W


def erdos_renyi(n, rng, p=0.1):
    U = np.triu(rng.random((n, n)) < p, 1)
    W = U * rng.uniform(0.5, 1.5, (n, n))
    return W + W.T


def pref_attach(n, rng, m=2):
    """Barabasi-Albert preferential attachment, m edges per new node."""
    W = np.zeros((n, n))
    W[0, 1] = W[1, 0] = 1
    for v in range(2, n):
        deg = (W > 0).sum(1)[:v].astype(float)
        k = min(m, v)
        tgt = rng.choice(v, size=k, replace=False, p=deg / deg.sum())
        W[v, tgt] = W[tgt, v] = 1
    Wt = np.triu(W, 1) * rng.uniform(0.5, 1.5, (n, n))
    return Wt + Wt.T


def grid2d(side, rng):
    n = side * side
    W = np.zeros((n, n))
    for a in range(side):
        for b in range(side):
            i = a * side + b
            if b + 1 < side:
                W[i, i + 1] = W[i + 1, i] = 1
            if a + 1 < side:
                W[i, i + side] = W[i + side, i] = 1
    Wt = np.triu(W, 1) * rng.uniform(0.5, 1.5, (n, n))
    return Wt + Wt.T


def ring_of_cliques(k, c, rng):
    n = k * c
    W = np.zeros((n, n))
    for q in range(k):
        idx = np.arange(q * c, (q + 1) * c)
        W[np.ix_(idx, idx)] = 1
        a, b = q * c, ((q + 1) % k) * c + 1
        W[a, b] = W[b, a] = 1
    np.fill_diagonal(W, 0)
    Wt = np.triu(W, 1) * rng.uniform(0.5, 1.5, (n, n))
    return Wt + Wt.T


def ensure_connected(W, rng):
    """Attach isolated nodes to a random neighbour so every degree is positive."""
    W = W.copy()
    n = W.shape[0]
    for i in np.where(W.sum(1) == 0)[0]:
        j = rng.choice([k for k in range(n) if k != i])
        W[i, j] = W[j, i] = rng.uniform(0.5, 1.5)
    return W


def perturb(W, frac, rng):
    """Resample a fraction of the edges: delete them and add as many new random edges."""
    W = W.copy()
    n = W.shape[0]
    I, J = np.triu_indices(n, 1)
    on = np.where(W[I, J] > 0)[0]
    off = np.where(W[I, J] == 0)[0]
    m = max(1, int(round(frac * len(on))))
    rem = rng.choice(on, m, replace=False)
    add = rng.choice(off, m, replace=False)
    vals = W[I[rem], J[rem]].copy()
    rng.shuffle(vals)
    W[I[rem], J[rem]] = W[J[rem], I[rem]] = 0
    W[I[add], J[add]] = W[J[add], I[add]] = vals
    return ensure_connected(W, rng)


def n_nodes(W):
    return W.shape[0]


def smooth_signals(W, p, rng, noise_var=0.01):
    """x ~ N(0, L^+) + white noise: low-pass (smooth) signals on the graph."""
    L = laplacian(W)
    lam, U = np.linalg.eigh(L)
    h = np.zeros_like(lam)
    h[lam > 1e-9] = 1.0 / np.sqrt(lam[lam > 1e-9])
    h = h / np.sqrt(np.mean(h ** 2) * len(h) / n_nodes(W))  # unit avg nodal variance
    X = U @ (h[:, None] * rng.standard_normal((len(lam), p)))
    return X + np.sqrt(noise_var) * rng.standard_normal(X.shape)


# ---------------------------------------------------------------- solvers
def prox_f(wbar, z, tau, beta):
    return np.maximum(wbar - 2 * tau * z, 0) / (2 * tau * beta + 1)


def prox_g(vbar, tau, alpha):
    return 0.5 * (vbar + np.sqrt(vbar ** 2 + 4 * tau * alpha))


class PADMMState:
    def __init__(self, E, rho, alpha, beta, c1=0.9, c2=0.9, w0=None):
        self.E, self.rho, self.alpha, self.beta = E, rho, alpha, beta
        self.t1 = c1 / (rho * E.S2)
        self.t2 = c2 / rho
        self.w = np.ones(E.r) * 0.1 if w0 is None else w0.copy()
        self.v = E.S(self.w)
        self.lam = np.zeros(E.n)

    def step(self, z):
        E, rho = self.E, self.rho
        wbar = self.w - self.t1 * rho * E.St(E.S(self.w) - self.v + self.lam / rho)
        self.w = prox_f(wbar, z, self.t1, self.beta)
        Sw = E.S(self.w)
        vbar = (1 - rho * self.t2) * self.v + rho * self.t2 * Sw + self.t2 * self.lam
        self.v = prox_g(vbar, self.t2, self.alpha)
        self.lam = self.lam + rho * (Sw - self.v)
        return self.w


def objective(E, w, z, alpha, beta):
    d = E.S(w)
    if np.any(d <= 0):
        return np.inf
    return 2 * z @ w + beta * w @ w - alpha * np.sum(np.log(d))


def batch_solve(E, z, alpha, beta, rho=1.0, iters=30000, tol=1e-10):
    st = PADMMState(E, rho, alpha, beta)
    for k in range(iters):
        w_old = st.w
        st.step(z)
        if k > 100 and np.linalg.norm(st.w - w_old) <= tol * max(1, np.linalg.norm(st.w)):
            break
    return st.w


class OnlinePG:
    """Online proximal gradient on the primal (Saboksayr, Mateos & Cetin, EUSIPCO'21)."""

    def __init__(self, E, alpha, beta, step, w0=None):
        self.E, self.alpha, self.beta, self.mu = E, alpha, beta, step
        self.w = np.ones(E.r) * 0.1 if w0 is None else w0.copy()

    def step(self, z):
        E = self.E
        d = np.maximum(E.S(self.w), 1e-6)
        grad = 2 * z + 2 * self.beta * self.w - self.alpha * E.St(1.0 / d)
        self.w = np.maximum(self.w - self.mu * grad, 0)
        return self.w


class OnlineDPG:
    """One dual-based proximal-gradient step per sample (Saboksayr & Mateos, ICASSP'23)."""

    def __init__(self, E, alpha, beta, c=1.0, w0=None):
        self.E, self.alpha, self.beta = E, alpha, beta
        self.Lc = E.S2 / (2 * beta) / c  # Lipschitz const of dual gradient; step 1/Lc
        self.y = np.zeros(E.n)
        self.w = np.ones(E.r) * 0.1 if w0 is None else w0.copy()

    def step(self, z):
        E, L = self.E, self.Lc
        self.w = np.maximum(E.St(self.y) - 2 * z, 0) / (2 * self.beta)
        Sw = E.S(self.w)
        u = Sw - L * self.y
        self.y = self.y - Sw / L + prox_g(u, L, self.alpha) / L
        return self.w


class OPADMM:
    """Online proximal ADMM: running average of z + one PADMM iteration per sample."""

    def __init__(self, E, rho, alpha, beta, gamma=None, w0=None):
        self.st = PADMMState(E, rho, alpha, beta, w0=w0)
        self.gamma = gamma  # None -> 1/k (infinite memory)
        self.zbar = np.zeros(E.r)
        self.k = 0

    def step(self, z, x=None):
        self.k += 1
        g = 1.0 / self.k if self.gamma is None else max(self.gamma, 1.0 / self.k)
        self.zbar = (1 - g) * self.zbar + g * z
        return self.st.step(self.zbar)

    @property
    def w(self):
        return self.st.w


class CAOPADMM:
    """Change-aware OPADMM (proposed).

    Two time scales of pairwise dissimilarities are kept: the slow, restartable
    average zbar that drives the PADMM updates, and a fast EWMA zf (step eta).
    Edge-innovation statistic on the learned support E_k = {e : w_e > eps*max w}:
        D_k = mean_{e in E_k} [ log(zf_e / zbar_e) ]^2 ,
    i.e. how strongly recent data disagree with the long-run dissimilarities on
    the edges the algorithm currently believes in. D_k is standardised with
    statistics calibrated after each restart; an alarm is raised when it exceeds h.
    On an alarm the slow average is re-seeded with the fast one (which already
    holds post-change data) and the forgetting schedule is restarted,
        gamma_k = max(gamma_min, 1/(k - k_c + m0)),  m0 = effective size of zf,
    while (w, v, lambda) are warm-started.
    """

    def __init__(self, E, rho, alpha, beta, gamma_min=2e-3, gamma_max=1.0, eta=0.05, h=6.0,
                 eps=0.1, burn=200, calib=200, reseed=True, w0=None):
        self.E = E
        self.st = PADMMState(E, rho, alpha, beta, w0=w0)
        self.gmin, self.gmax, self.eta, self.h, self.eps = gamma_min, gamma_max, eta, h, eps
        self.burn, self.calib, self.reseed = burn, calib, reseed
        self.m0 = 0.0
        self.zbar = None
        self.zf = None
        self.k = 0
        self.kc = 0
        self.buf = []
        self.mu = self.sd = None
        self.alarms = []
        self.trace = []

    def _restart(self):
        self.alarms.append(self.k)
        self.kc = self.k
        self.buf = []
        self.mu = self.sd = None
        if self.reseed and self.gmax >= 1.0:
            self.zbar = self.zf.copy()
            self.m0 = (2 - self.eta) / self.eta  # effective sample size of the EWMA
        else:
            self.m0 = 0.0

    def step(self, z, x=None):
        self.k += 1
        if self.zbar is None:
            self.zbar = z.copy()
            self.zf = z.copy()
        else:
            self.zf = (1 - self.eta) * self.zf + self.eta * z
            age = self.k - self.kc + self.m0
            g = max(self.gmin, min(self.gmax if self.alarms else 1.0, 1.0 / age))
            self.zbar = (1 - g) * self.zbar + g * z
        # --- edge-innovation statistic on the current learned support
        w = self.st.w
        sup = w > self.eps * (w.max() + 1e-12)
        D = np.nan
        stat = 0.0
        if sup.any():
            D = float(np.mean(np.log((self.zf[sup] + 1e-12) / (self.zbar[sup] + 1e-12)) ** 2))
        if self.k - self.kc > self.burn and np.isfinite(D):
            if self.mu is None:
                self.buf.append(D)
                if len(self.buf) >= self.calib:
                    self.mu = float(np.mean(self.buf))
                    self.sd = float(np.std(self.buf)) + 1e-12
            else:
                stat = (D - self.mu) / self.sd
                if stat > self.h:
                    self._restart()
        self.trace.append((self.k, D, stat))
        return self.st.step(self.zbar)

    @property
    def w(self):
        return self.st.w


# ---------------------------------------------------------------- metrics
def fscore(w_hat, w_true, rel_thr=0.1):
    est = w_hat > rel_thr * (w_hat.max() + 1e-12)
    tru = w_true > 0
    tp = np.sum(est & tru)
    if tp == 0:
        return 0.0
    prec, rec = tp / est.sum(), tp / tru.sum()
    return 2 * prec * rec / (prec + rec)


class Averaged:
    """Feeds a solver the running (or exponentially weighted) average of z."""

    def __init__(self, solver, gamma=None):
        self.s, self.gamma = solver, gamma
        self.zbar = None
        self.k = 0

    def step(self, z, x=None):
        self.k += 1
        g = 1.0 / self.k if self.gamma is None else max(self.gamma, 1.0 / self.k)
        self.zbar = z.copy() if self.zbar is None else (1 - g) * self.zbar + g * z
        return self.s.step(self.zbar)

    @property
    def w(self):
        return self.s.w

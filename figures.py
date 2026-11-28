"""Figures and tables for the paper, from results/*.pkl. Writes figs/*.png and results/summary.json."""
import pickle, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
FMT = FuncFormatter(lambda v, _: f'{v:g}')


def logfmt(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FMT)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))


os.makedirs('figs', exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 9,
                     'axes.titlesize': 9.5, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.linewidth': 0.8,
                     'grid.color': '#e4e4e4', 'grid.linewidth': 0.6})
STYLE = {  # fixed colour order + linestyle so identity never rests on colour alone
    'CA-OPADMM': dict(color='#2a78d6', ls='-', lw=1.8, zorder=5),
    'OPADMM': dict(color='#eb6834', ls='--', lw=1.5, zorder=4),
    'Online DPG': dict(color='#1baf7a', ls='-.', lw=1.4, zorder=3),
    'Online PG': dict(color='#eda100', ls=':', lw=1.6, zorder=2),
    'Oracle restart': dict(color='#555555', ls=(0, (1, 1)), lw=1.1, zorder=1),
}
MODELS = ['RGG', 'ER', 'PA']
TITLES = {'RGG': 'Random geometric (Gaussian kernel)', 'ER': 'Erdős–Rényi', 'PA': 'Preferential attachment'}
summary = {}


def mean_curve(res, model, dyn, alg, key='err'):
    seeds = sorted(s for (m, d, s) in res if m == model and d == dyn)
    return np.array([res[(model, dyn, s)][alg][key] for s in seeds])


def det_stats(alarm_lists, cps, window=300):
    hits, delays, fas = 0, [], 0
    for al in alarm_lists:
        for c in cps:
            d = [t - c for t in al if 0 <= t - c <= window]
            if d:
                hits += 1
                delays.append(min(d))
        fas += sum(1 for t in al if not any(0 <= t - c <= window for c in cps))
    return hits, len(alarm_lists) * len(cps), (float(np.mean(delays)) if delays else None), fas


main = pickle.load(open('results/main.pkl', 'rb'))

# ---------------- Fig. 1 stationary
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=False)
for ax, m in zip(axs, MODELS):
    for alg in ['Online PG', 'Online DPG', 'OPADMM', 'CA-OPADMM']:
        E = mean_curve(main, m, 0, alg)
        ax.semilogy(np.arange(1, E.shape[1] + 1), np.median(E, 0), label=alg, **STYLE[alg])
    ax.set_title(TITLES[m])
    ax.set_xlabel('time index $k$')
    ax.grid(True, which='major')
    ax.set_xlim(0, 2000)
    logfmt(ax)
axs[0].set_ylabel(r'$\|\mathbf{w}^{(k)}-\hat{\mathbf{w}}\|_2/\|\hat{\mathbf{w}}\|_2$')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
fig.savefig('figs/fig1_stationary.png', dpi=300, bbox_inches='tight')
plt.close(fig)

stat = {}
for m in MODELS:
    stat[m] = {}
    for alg in ['Online PG', 'Online DPG', 'OPADMM', 'CA-OPADMM']:
        E = mean_curve(main, m, 0, alg)
        seeds = sorted(s for (mm, d, s) in main if mm == m and d == 0)
        al = [main[(m, 0, s)][alg]['alarms'] for s in seeds]
        stat[m][alg] = dict(err500=float(np.median(E[:, 499])), err2000=float(np.median(E[:, -1])),
                            fa=int(sum(len(a) for a in al)),
                            cpu_us=float(np.mean([main[(m, 0, s)][alg]['cpu'] for s in seeds]) / 2000 * 1e6))
summary['stationary'] = stat

# ---------------- Fig. 2 dynamic
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
algs_dyn = ['Online PG', 'Online DPG', 'OPADMM', 'CA-OPADMM', 'Oracle restart']
for ax, m in zip(axs, MODELS):
    for alg in algs_dyn:
        E = mean_curve(main, m, 1, alg)
        ax.semilogy(np.arange(1, E.shape[1] + 1), np.median(E, 0), label=alg, **STYLE[alg])
    for c in (1000, 2000):
        ax.axvline(c, color='#999999', lw=0.7, ls='-', zorder=0)
    ax.set_title(TITLES[m])
    ax.set_xlabel('time index $k$')
    ax.grid(True, which='major')
    ax.set_xlim(0, 3000)
    logfmt(ax)
axs[0].set_ylabel(r'$\|\mathbf{w}^{(k)}-\hat{\mathbf{w}}_s\|_2/\|\hat{\mathbf{w}}_s\|_2$')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
fig.savefig('figs/fig2_dynamic.png', dpi=300, bbox_inches='tight')
plt.close(fig)

dyn = {}
for m in MODELS:
    dyn[m] = {}
    seeds = sorted(s for (mm, d, s) in main if mm == m and d == 1)
    for alg in algs_dyn:
        E = mean_curve(main, m, 1, alg)
        F = mean_curve(main, m, 1, alg, 'f')
        al = [main[(m, 1, s)][alg]['alarms'] for s in seeds]
        hits, tot, delay, fa = det_stats(al, (1000, 2000))
        dyn[m][alg] = dict(err_post=float(E[:, 1000:].mean()),
                           err_end=float(np.mean([E[:, c - 200:c].mean() for c in (2000, 3000)])),
                           f_end=float(np.mean([F[:, c // 50 - 4:c // 50].mean() for c in (2000, 3000)])),
                           hits=hits, tot=tot, delay=delay, fa=fa,
                           cpu_us=float(np.mean([main[(m, 1, s)][alg]['cpu'] for s in seeds]) / 3000 * 1e6))
summary['dynamic'] = dyn

# ---------------- Fig. 3 detector trace (first PA and ER dynamic runs)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1))
for ax, m in zip(axs, ['PA', 'ER']):
    tr = main[(m, 1, 0)]['CA-OPADMM']['trace']
    al = main[(m, 1, 0)]['CA-OPADMM']['alarms']
    st_ = np.where(tr[:, 2] == 0.0, np.nan, tr[:, 2])
    ax.plot(tr[:, 0], st_, color='#2a78d6', lw=1.0, label='standardised statistic $\\tilde D_k$')
    ax.axhline(6.0, color='#d03b3b', lw=1.0, ls='--', label='threshold $h=6$')
    for c in (1000, 2000):
        ax.axvline(c, color='#999999', lw=0.7, zorder=0)
    for t in al:
        ax.plot([t], [6.0], marker='v', ms=7, color='#222222', zorder=6)
    ax.set_xlim(0, 3000)
    ax.set_ylim(-4, max(12, np.nanmax(st_) * 1.05))
    ax.set_title(f'{TITLES[m]} (alarms at k = {", ".join(map(str, al))})')
    ax.set_xlabel('time index $k$')
    ax.grid(True)
axs[0].legend(loc='upper left', frameon=False)
fig.tight_layout()
fig.savefig('figs/fig3_detector.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# ---------------- q sweep
if os.path.exists('results/q.pkl'):
    qr = pickle.load(open('results/q.pkl', 'rb'))
    QS = sorted({q for (_, q, _) in qr})
    sweep = {}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    for ax, m in zip(axs, MODELS):
        sweep[m] = {}
        for alg in ['OPADMM', 'CA-OPADMM']:
            ys = []
            for q in QS:
                seeds = sorted(s for (mm, qq, s) in qr if mm == m and qq == q)
                E = np.array([qr[(m, q, s)][alg]['err'] for s in seeds])
                al = [qr[(m, q, s)][alg]['alarms'] for s in seeds]
                hits, tot, delay, fa = det_stats(al, (1000, 2000))
                e_end = float(np.mean([E[:, c - 200:c].mean() for c in (2000, 3000)]))
                sweep[m].setdefault(str(q), {})[alg] = dict(err_post=float(E[:, 1000:].mean()), err_end=e_end,
                                                            hits=hits, tot=tot, delay=delay, fa=fa)
                ys.append(e_end)
            ax.plot(QS, ys, marker='o', ms=4, label=alg, **{k: v for k, v in STYLE[alg].items() if k != 'zorder'})
        ax.set_title(TITLES[m])
        ax.set_xlabel('fraction of edges resampled $q$')
        ax.grid(True)
    axs[0].set_ylabel('end-of-segment error')
    axs[0].set_ylim(bottom=0)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig('figs/fig4_qsweep.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    summary['qsweep'] = sweep

# ---------------- sensitivity
if os.path.exists('results/sens.pkl'):
    sr = pickle.load(open('results/sens.pkl', 'rb'))
    keys = list(next(iter(sr.values())).keys())
    sens = {}
    for key in keys:
        fa = sum(v[key]['fa'] for v in sr.values())
        hits, tot, delay, _ = det_stats([v[key]['alarms'] for v in sr.values()], (1000, 2000))
        n_stat = len(sr) * 5000
        sens[f'{key[0]}|{key[1]}'] = dict(fa_per_1e4=fa / n_stat * 1e4, det=hits / tot, delay=delay)
    summary['sensitivity'] = sens

# ---------------- structured graphs
if os.path.exists('results/struct.pkl'):
    best, st = pickle.load(open('results/struct.pkl', 'rb'))
    out = {'hyper': {k: [float(v[1]), float(v[2])] for k, v in best.items()}}
    for m in sorted({k[0] for k in st}):
        seeds = sorted(s for (mm, s) in st if mm == m)
        out[m] = {}
        for alg in ['Online PG', 'Online DPG', 'OPADMM', 'CA-OPADMM']:
            E = np.array([st[(m, s)][alg]['err'] for s in seeds])
            al = [st[(m, s)][alg]['alarms'] for s in seeds]
            hits, tot, delay, fa = det_stats(al, (1000, 2000))
            out[m][alg] = dict(err_post=float(E[:, 1000:].mean()),
                               err_end=float(np.mean([E[:, c - 200:c].mean() for c in (2000, 3000)])),
                               hits=hits, tot=tot, delay=delay, fa=fa)
    summary['structured'] = out

json.dump(summary, open('results/summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))

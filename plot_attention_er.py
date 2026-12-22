"""
    Attention scores vs effective resistance (ER), from SAVED CHECKPOINTS.
    Independent of training: train as usual (e.g. run_zinc.sh), then point this
    script at any checkpoint(s) it produced.

    Usage (run from anywhere):
        python plot_attention_er.py --ckpt out/<...>/checkpoints/<RUN>/RUN_/epoch_N.pkl
        python plot_attention_er.py --ckpt <lappe_ckpt.pkl> <lappe_er_ckpt.pkl> --labels LapPE LapPE+ER --with_init

    For each checkpoint the run's settings (dataset, full_graph, pos_enc_dim,
    BN/LN, L, heads, ...) are read from <out_dir>/configs/config_<RUN>.txt, which
    main_*.py writes automatically, so the model is rebuilt exactly as trained.
    (If that file is missing, pass it with --run_config, one per checkpoint.)

    What is computed (test split, model in eval mode):
      * per graph, on the ORIGINAL sparse graph: R_norm (normalized-Laplacian ER), R_comb (combinatorial ER, = networkx resistance_distance) and
        hop distance (SPD)
      * the normalized attention alpha_{j->i} of every layer and head
      * per attention row (one target node i over its sources j) the Spearman correlation
        rho(alpha, R): negative = attention DECREASES with effective resistance
      * partial rho(alpha, R_norm | SPD): does attention follow ER beyond hop distance?

    Output (--out_dir, default attention_er_plots/<dataset>/):
        er_vs_attention_R_norm.png   MAIN FIGURE: ER (x) vs attention (y), rows = runs, cols = layers
        er_vs_attention_R_comb.png   same with combinatorial ER
        layer_curves.png             rho per layer for all runs
        head_heatmap_<run>.png       rho per (layer, head)
        example_<run>.png            one graph: attention matrices next to R_norm
        summary.csv                  all metrics per run / layer / head
    Datasets supported: ZINC, SBM_PATTERN, SBM_CLUSTER, MNIST, CIFAR10 (Laplacian PE runs).
    (Superpixel kNN graphs are directed; ER, SPD are computed on their undirected version.)
"""
import argparse
import ast
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import dgl
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import MaxNLocator

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from utils.effective_resistance import effective_resistance_matrices, shortest_path_matrix  # noqa: E402


class DotDict(dict):
    """Needed to unpickle the SBM datasets (pickled with a __main__.DotDict, as in main_*.py)."""
    def __init__(self, **kwds):
        self.update(kwds)
        self.__dict__ = self


# =============================================================================
#  run settings from the config_*.txt written by main_*.py
# =============================================================================
def config_for_ckpt(ckpt):
    """<out_dir>/checkpoints/<RUN>/RUN_/epoch_N.pkl  ->  <out_dir>/configs/config_<RUN>.txt"""
    run_dir = os.path.dirname(os.path.dirname(ckpt))
    out_dir = os.path.dirname(os.path.dirname(run_dir))
    cfg = os.path.join(out_dir, 'configs', 'config_' + os.path.basename(run_dir) + '.txt')
    return cfg if os.path.isfile(cfg) else None


def read_run_config(path):
    with open(path) as f:
        txt = f.read()
    m = re.search(r'Dataset:\s*([^,\n]+)', txt)
    dataset = m.group(1).strip() if m else None
    m = re.search(r'Model:\s*(\S+)', txt)
    model = m.group(1).strip() if m else 'GraphTransformer'
    m = re.search(r'^net_params=(\{.*\})\s*$', txt, re.M)
    if not m:
        raise ValueError(f"no net_params found in {path}")
    s = re.sub(r"device\(type='(\w+)'(?:,\s*index=\d+)?\)", r"'\1'", m.group(1))
    s = re.sub(r"\b(?:np|numpy)\.\w+\(([^()]*)\)", r"\1", s)       # np.int64(5) -> 5
    return dataset, model, ast.literal_eval(s)


def default_label(net_params, ckpt):
    name = 'LapPE'
    if str(net_params.get('er', False)) == 'True':
        name += '+ER'
    if str(net_params.get('lwi', False)) == 'True':
        name += '+LWI'
    m = re.search(r'epoch_(\d+)\.pkl$', ckpt)
    return f"{name} (epoch {m.group(1)})" if m else name


# =============================================================================
#  model / data
# =============================================================================
def dataset_modules(dataset):
    if dataset == 'ZINC':
        from nets.molecules_graph_regression.load_net import gnn_model
        import data.molecules as dmod
    elif dataset in ('SBM_PATTERN', 'SBM_CLUSTER'):
        from nets.SBMs_node_classification.load_net import gnn_model
        import data.SBMs as dmod
    elif dataset in ('MNIST', 'CIFAR10'):
        from nets.superpixels_graph_classification.load_net import gnn_model
        import data.superpixels as dmod
    else:
        raise ValueError(f"dataset {dataset} not supported (ZINC, SBM_PATTERN, SBM_CLUSTER, MNIST, CIFAR10)")
    return gnn_model, dmod


def build_model(dataset, model_name, net_params, ckpt, device, seed):
    gnn_model, _ = dataset_modules(dataset)
    p = dict(net_params)
    p['device'] = device
    p['gpu_id'] = 0
    torch.manual_seed(seed)
    model = gnn_model(model_name, p)
    if ckpt != 'init':
        model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    return model.to(device).eval()


def prepare_graph(g, dmod, net_params):
    """Model input exactly as in training: Laplacian PE on the sparse graph, then optional full graph."""
    if not net_params.get('lap_pos_enc', False):
        raise ValueError("only runs with lap_pos_enc=True are supported")
    g = dmod.laplacian_positional_encoding(g, net_params['pos_enc_dim'])
    g.ndata["feat"] = g.ndata["feat"] if not g.ndata["feat"].is_floating_point() else g.ndata["feat"].float()  # superpixels store fp16; collate() casts
    if "feat" in g.edata and g.edata["feat"].is_floating_point():
        g.edata["feat"] = g.edata["feat"].float()
    # runs trained with the ER attention bias (er=True, LapPE only) need g.edata['ER'] as input
    if net_params.get('er', False):
        if not hasattr(dmod, 'compute_effective_resistance'):
            raise ValueError("er=True is only implemented for the superpixel datasets")
        g = dmod.compute_effective_resistance(g)
    if str(net_params['full_graph']) == 'True':
        g = dmod.make_full_graph(g)
    return g


# =============================================================================
#  per-row (per target node) statistics, vectorised
# =============================================================================
def segment_sum(x, starts):
    return np.add.reduceat(x, starts, axis=0)


def grouped_spearman(X, y, grp, starts, counts):
    """Spearman within each group between each column of X [E, K] and y [E]; NaN if undefined."""
    rX = pd.DataFrame(X).groupby(grp).rank(method='average').to_numpy(dtype=np.float64)
    ry = pd.Series(y).groupby(grp).rank(method='average').to_numpy(dtype=np.float64)
    cnt = counts.astype(np.float64)
    gi = np.repeat(np.arange(len(starts)), counts)
    dX = rX - (segment_sum(rX, starts) / cnt[:, None])[gi]
    dy = ry - (segment_sum(ry, starts) / cnt)[gi]
    vX, vy = segment_sum(dX ** 2, starts), segment_sum(dy ** 2, starts)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = segment_sum(dX * dy[:, None], starts) / np.sqrt(vX * vy[:, None])
    r[(counts < 3)[:, None] | (vX < 1e-12) | (vy < 1e-12)[:, None]] = np.nan
    return r


def partial_corr(r_xy, r_xz, r_yz):
    with np.errstate(invalid='ignore', divide='ignore'):
        den = np.sqrt((1 - r_xz ** 2) * (1 - r_yz ** 2))
        out = (r_xy - r_xz * r_yz) / den
    out[~np.isfinite(out) | (den < 1e-6)] = np.nan
    return out


# =============================================================================
#  analysis of one run
# =============================================================================
def analyse_run(model, graphs, mats, net_params, device, args, rng):
    """graphs: prepared model-input graphs; mats: per graph dict(R_norm, R_comb, SPD)."""
    L, H = net_params['L'], net_params['n_heads']
    K = L * (H + 1)                                  # H heads + head-mean per layer
    total_edges = sum(g.num_edges() for g in graphs)
    p_sample = min(1.0, args.edge_sample / max(1, total_edges))
    acc = {k: [] for k in ['rho_norm', 'rho_comb', 'rho_spd', 'partial', 'row_graph']}
    samp = {k: [] for k in ['alpha_rel', 'R_norm', 'R_comb', 'SPD']}

    for b0 in tqdm(range(0, len(graphs), args.batch_size), desc='attention', leave=False):
        batch = graphs[b0:b0 + args.batch_size]
        bg = dgl.batch(batch).to(device)
        with torch.no_grad():
            _, attn = model(bg, bg.ndata['feat'], bg.edata['feat'], bg.ndata['lap_pos_enc'], return_attn=True)
        attn = torch.stack(attn, 1).cpu().numpy().astype(np.float64)         # [E, L, H]
        attn = np.concatenate([attn, attn.mean(-1, keepdims=True)], -1).reshape(-1, K)
        e_off = np.concatenate([[0], np.cumsum(bg.batch_num_edges().cpu().numpy())])

        D, Rn, Rc, Sp, A, G = [], [], [], [], [], []
        node_off = 0
        for j, g in enumerate(batch):
            u, v = (t.numpy() for t in g.edges())
            m = mats[b0 + j]
            rn = m['R_norm'][u, v]
            keep = np.isfinite(rn) & (u != v)
            D.append(v[keep] + node_off); Rn.append(rn[keep]); Rc.append(m['R_comb'][u, v][keep])
            Sp.append(m['SPD'][u, v][keep]); A.append(attn[e_off[j]:e_off[j + 1]][keep])
            G.append(np.full(keep.sum(), b0 + j))
            node_off += g.num_nodes()
        dst = np.concatenate(D)
        if len(dst) == 0:
            continue
        o = np.argsort(dst, kind='stable')
        dst = dst[o]
        Rn, Rc, Sp = (np.concatenate(x).astype(np.float64)[o] for x in (Rn, Rc, Sp))
        A, Gr = np.concatenate(A)[o], np.concatenate(G)[o]
        _, starts, counts = np.unique(dst, return_index=True, return_counts=True)
        gi = np.repeat(np.arange(len(starts)), counts)
        A = A / segment_sum(A, starts)[gi]          # renormalise over kept edges (disconnected graphs)

        rho_n = grouped_spearman(A, Rn, dst, starts, counts)
        rho_s = grouped_spearman(A, Sp, dst, starts, counts)
        r_ns = grouped_spearman(Rn[:, None], Sp, dst, starts, counts)[:, 0]
        acc['rho_norm'].append(rho_n)
        acc['rho_comb'].append(grouped_spearman(A, Rc, dst, starts, counts))
        acc['rho_spd'].append(rho_s)
        acc['partial'].append(partial_corr(rho_n, rho_s, r_ns[:, None]))
        acc['row_graph'].append(Gr[starts])

        take = rng.random(len(Rn)) < p_sample
        samp['alpha_rel'].append((A[take] * counts[gi][take, None]).astype(np.float32))   # alpha * deg
        samp['R_norm'].append(Rn[take]); samp['R_comb'].append(Rc[take]); samp['SPD'].append(Sp[take])

    acc = {k: np.concatenate(v, 0) for k, v in acc.items()}
    samp = {k: np.concatenate(v, 0) for k, v in samp.items()}
    cols = [(l, h) for l in range(L) for h in list(range(H)) + ['mean']]
    rows = []
    for k, (l, h) in enumerate(cols):
        r = acc['rho_norm'][:, k]
        rows.append(dict(layer=l + 1, head=h,
                         rho_R_norm=np.nanmean(r),
                         rho_R_comb=np.nanmean(acc['rho_comb'][:, k]),
                         rho_SPD=np.nanmean(acc['rho_spd'][:, k]) if np.isfinite(acc['rho_spd'][:, k]).any() else np.nan,
                         partial_rho_R_norm_given_SPD=np.nanmean(acc['partial'][:, k]) if np.isfinite(acc['partial'][:, k]).any() else np.nan,
                         frac_rows_attn_decreasing=float(np.mean(r[np.isfinite(r)] < 0)) if np.isfinite(r).any() else np.nan,
                         n_rows=int(np.isfinite(r).sum())))
    return pd.DataFrame(rows), acc, samp, cols


def graph_attention(model, g, device):
    """Head-mean attention matrices [L, n, n] (M[l, i, j] = attention of target i on source j)."""
    bg = dgl.batch([g]).to(device)
    with torch.no_grad():
        _, attn = model(bg, bg.ndata['feat'], bg.edata['feat'], bg.ndata['lap_pos_enc'], return_attn=True)
    u, v = (t.numpy() for t in g.edges())
    n = g.num_nodes()
    M = np.full((len(attn), n, n), np.nan)
    for l, a in enumerate(attn):
        M[l, v, u] = a.mean(-1).cpu().numpy()
    return M


# =============================================================================
#  plotting
# =============================================================================
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
SEQ = LinearSegmentedColormap.from_list('seq', ['#cde2fb', '#86b6ef', '#2a78d6', '#1c5cab', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div', ['#0d366b', '#2a78d6', '#86b6ef', '#f0efec', '#f0a3a2', '#e34948', '#8c1c1c'])
plt.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'lines.linewidth': 2,
})
ER_NAME = {'R_norm': 'effective resistance (normalized Laplacian)',
           'R_comb': 'effective resistance (combinatorial Laplacian)'}


def plot_er_vs_attention(runs, er_key, layers, out):
    """MAIN FIGURE. rows = runs, cols = layers; x = ER, y = attention relative to uniform."""
    xmax = np.nanpercentile(np.concatenate([r['samp'][er_key] for r in runs]), 99.5)
    fig, axes = plt.subplots(len(runs), len(layers), figsize=(4.3 * len(layers), 3.3 * len(runs)),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    hb = None
    for ri, run in enumerate(runs):
        for ci, l in enumerate(layers):
            ax = axes[ri, ci]
            k = run['cols'].index((l - 1, 'mean'))
            x, y = run['samp'][er_key], run['samp']['alpha_rel'][:, k]
            ok = np.isfinite(x) & (y > 0) & (x <= xmax)
            x, y = x[ok], y[ok]
            hb = ax.hexbin(x, y, gridsize=40, yscale='log', bins='log', cmap=SEQ, mincnt=1,
                           extent=(0, xmax, -2.5, 1.3))
            edges = np.unique(np.quantile(x, np.linspace(0, 1, 16)))
            idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            xc, q1, q2, q3 = [], [], [], []
            for i in range(len(edges) - 1):
                yi = y[idx == i]
                if len(yi) > 20:
                    xc.append(np.median(x[idx == i])); a, b, c = np.percentile(yi, [25, 50, 75])
                    q1.append(a); q2.append(b); q3.append(c)
            ax.fill_between(xc, q1, q3, color=SERIES[1], alpha=0.25, linewidth=0, label='IQR')
            ax.plot(xc, q2, color=SERIES[1], marker='o', markersize=4, label='binned median')
            ax.axhline(1, color=INK2, linewidth=0.8, linestyle='--')
            s = run['summary']
            rho = s[(s['head'] == 'mean') & (s['layer'] == l)]['rho_' + er_key].iloc[0]
            ax.text(0.97, 0.95, f'ρ(α, R) = {rho:+.2f}', transform=ax.transAxes, ha='right', va='top',
                    fontsize=9, bbox=dict(boxstyle='round,pad=0.25', fc=SURF, ec=GRID))
            if ri == 0:
                ax.set_title(f'layer {l}', loc='left')
            if ci == 0:
                ax.set_ylabel(f"{run['label']}\n\nattention α·deg (1 = uniform)")
            if ri == len(runs) - 1:
                ax.set_xlabel(ER_NAME[er_key])
    axes[0, 0].legend(frameon=False, fontsize=8, loc='lower left')
    fig.colorbar(hb, ax=axes[:, -1].tolist(), label='node pairs (log10 count)', shrink=0.6)
    fig.suptitle('Effective resistance vs attention score (head-averaged). ρ = per-node Spearman; '
                 'negative = attention falls as resistance grows', x=0.01, ha='left', fontweight='bold')
    fig.savefig(os.path.join(out, f'er_vs_attention_{er_key}.png'), dpi=180)
    plt.close(fig)


def plot_layer_curves(runs, out):
    metrics = [('rho_R_norm', 'ρ(α, R_norm)'), ('rho_R_comb', 'ρ(α, R_comb)'),
               ('partial_rho_R_norm_given_SPD', 'partial ρ(α, R_norm | hop distance)')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
    for ax, (m, title) in zip(axes, metrics):
        for i, run in enumerate(runs):
            s = run['summary']; s = s[s['head'] == 'mean'].sort_values('layer')
            ax.plot(s['layer'], s[m], color=SERIES[i % len(SERIES)], marker='o', markersize=5, label=run['label'])
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(title, loc='left'); ax.set_xlabel('layer')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel('mean per-node Spearman\n(negative = attention falls with ER)')
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, 'layer_curves.png'), dpi=180)
    plt.close(fig)


def plot_head_heatmap(run, out):
    s = run['summary']; s = s[s['head'] != 'mean'].copy(); s['head'] = s['head'].astype(int)
    M = s.pivot(index='layer', columns='head', values='rho_R_norm')
    lim = max(np.nanmax(np.abs(M.to_numpy())), 1e-3)
    fig, ax = plt.subplots(figsize=(0.55 * M.shape[1] + 2.6, 0.4 * M.shape[0] + 1.6), constrained_layout=True)
    im = ax.imshow(M.to_numpy(), cmap=DIV, vmin=-lim, vmax=lim, aspect='auto')
    for (r, c), v in np.ndenumerate(M.to_numpy()):
        if np.isfinite(v):
            ax.text(c, r, f'{v:.2f}', ha='center', va='center', fontsize=7, color=SURF if abs(v) > 0.6 * lim else INK)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns)
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
    ax.set_xlabel('head'); ax.set_ylabel('layer'); ax.grid(False)
    ax.set_title(f"{run['label']}: ρ(α, R_norm) per head\n(blue = attention falls with ER)", loc='left', fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(os.path.join(out, f"head_heatmap_{run['tag']}.png"), dpi=180)
    plt.close(fig)


def plot_example(run, ex, out):
    M, Rn, gidx = ex['attn'], ex['R_norm'], ex['graph']
    L = M.shape[0]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9), constrained_layout=True)
    vals = M[np.isfinite(M)]
    norm = LogNorm(vmin=max(vals[vals > 0].min(), 1e-4), vmax=vals.max())
    for ax, l in zip(axes[:2], [0, L - 1]):
        im = ax.imshow(M[l], cmap=SEQ, norm=norm)
        ax.set_title(f'attention, layer {l + 1}', loc='left', fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    im = axes[2].imshow(np.where(np.isfinite(Rn), Rn, np.nan), cmap=SEQ.reversed())
    axes[2].set_title('R_norm (dark = low resistance)', loc='left', fontsize=10)
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    for ax in axes[:3]:
        ax.grid(False); ax.set_xlabel('source node j'); ax.set_ylabel('target node i')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    # scatter of this graph's pairs, layer 1
    ax = axes[3]
    n = M.shape[1]
    off = ~np.eye(n, dtype=bool) & np.isfinite(M[0]) & np.isfinite(Rn)
    deg = np.isfinite(M[0]).sum(1, keepdims=True)
    ax.scatter(Rn[off], (M[0] * deg)[off], s=10, color=SERIES[0], alpha=0.6, edgecolors='none')
    ax.axhline(1, color=INK2, linewidth=0.8, linestyle='--')
    ax.set_yscale('log'); ax.set_xlabel('R_norm'); ax.set_ylabel('attention α·deg, layer 1')
    ax.set_title(f"this graph: ρ = {ex['rho']:+.2f} (layer 1)", loc='left', fontsize=10)
    fig.suptitle(f"{run['label']}: test graph #{gidx} (row i = attention of node i)", x=0.01, ha='left', fontweight='bold')
    fig.savefig(os.path.join(out, f"example_{run['tag']}.png"), dpi=180)
    plt.close(fig)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', nargs='+', required=True, help='checkpoint .pkl file(s) saved by main_*.py')
    ap.add_argument('--labels', nargs='+', default=None, help='one label per checkpoint')
    ap.add_argument('--run_config', nargs='+', default=None,
                    help='config_*.txt per checkpoint (only if it cannot be found automatically)')
    ap.add_argument('--with_init', action='store_true',
                    help='also analyse the first checkpoint\'s architecture at random init (prior without training)')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--max_graphs', type=int, default=None, help='graphs analysed [ZINC 1000, SBM/MNIST/CIFAR10 200]; <=0 = all')
    ap.add_argument('--layers', type=int, nargs='+', default=None, help='layers in the main figure [first, middle, last]')
    ap.add_argument('--example_graph', type=int, default=None,
                    help='test-graph index for example_*.png [graph with the median layer-1 rho of the first run]')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--edge_sample', type=int, default=200000, help='node pairs kept per run for the scatter plots')
    ap.add_argument('--seed', type=int, default=41)
    ap.add_argument('--gpu', action='store_true', help='use CUDA if available')
    ap.add_argument('--out_dir', default=None, help='[attention_er_plots/<dataset>]')
    args = ap.parse_args()

    # resolve paths before moving to the repo root (datasets are read relative to it)
    ckpts = [os.path.abspath(c) for c in args.ckpt]
    cfgs = [os.path.abspath(c) for c in args.run_config] if args.run_config else [config_for_ckpt(c) for c in ckpts]
    if len(cfgs) != len(ckpts) or any(c is None for c in cfgs):
        missing = [k for k, c in zip(ckpts, cfgs) if c is None]
        sys.exit(f"config_*.txt not found for: {missing}\npass them with --run_config (one per checkpoint)")
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else None
    os.chdir(REPO)

    runs = []
    for i, (ck, cf) in enumerate(zip(ckpts, cfgs)):
        dataset, model_name, net_params = read_run_config(cf)
        label = args.labels[i] if args.labels and i < len(args.labels) else default_label(net_params, ck)
        runs.append(dict(ckpt=ck, cfg=cf, dataset=dataset, model=model_name, np=net_params, label=label))
    datasets = {r['dataset'] for r in runs}
    if len(datasets) != 1:
        sys.exit(f"all checkpoints must be from the same dataset, got {datasets}")
    dataset = datasets.pop()
    if args.with_init:
        r0 = runs[0]
        runs.insert(1, dict(r0, ckpt='init', label=f"{r0['label'].split(' (')[0]} (init)"))
    for r in runs:
        r['tag'] = re.sub(r'[^A-Za-z0-9]+', '_', r['label']).strip('_')
    out_dir = out_dir or os.path.join(REPO, 'attention_er_plots', dataset)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if (args.gpu and torch.cuda.is_available()) else 'cpu')

    # ---- data + ER (once)
    from data.data import LoadData
    _, dmod = dataset_modules(dataset)
    split = getattr(LoadData(dataset), args.split)
    max_graphs = args.max_graphs if args.max_graphs is not None else (1000 if dataset == 'ZINC' else 200)
    n = len(split.graph_lists) if max_graphs <= 0 else min(max_graphs, len(split.graph_lists))
    raw = [split.graph_lists[i] for i in range(n)]
    mats = []
    for g in tqdm(raw, desc='effective resistance'):
        A = g.adj_external(scipy_fmt='csr')
        Rc, Rn = effective_resistance_matrices(A)
        mats.append(dict(R_norm=Rn, R_comb=Rc, SPD=shortest_path_matrix(A)))

    # ---- each run
    example_graph = args.example_graph
    summaries = []
    for r in runs:
        print(f"\n== {r['label']}  ({r['ckpt']})")
        p = r['np']
        print(f"   full_graph={p.get('full_graph')} pos_enc_dim={p.get('pos_enc_dim')} "
              f"L={p.get('L')} heads={p.get('n_heads')} {'LN' if p.get('layer_norm') else 'BN'}")
        model = build_model(dataset, r['model'], p, r['ckpt'], device, args.seed)
        graphs = [prepare_graph(g, dmod, p) for g in tqdm(raw, desc='model input', leave=False)]
        summary, acc, samp, cols = analyse_run(model, graphs, mats, p, device, args, np.random.default_rng(args.seed))
        r.update(summary=summary, samp=samp, cols=cols)

        if example_graph is None:          # representative graph: median layer-1 rho of the first run
            k = cols.index((0, 'mean'))
            per_graph = pd.Series(acc['rho_norm'][:, k]).groupby(acc['row_graph']).mean().dropna()
            example_graph = int((per_graph - per_graph.median()).abs().idxmin())
        k = cols.index((0, 'mean'))
        rg = acc['rho_norm'][acc['row_graph'] == example_graph, k]
        r['example'] = dict(graph=example_graph, attn=graph_attention(model, graphs[example_graph], device),
                            R_norm=mats[example_graph]['R_norm'], rho=np.nanmean(rg) if np.isfinite(rg).any() else np.nan)

        s = summary[summary['head'] == 'mean']
        print(s[['layer', 'rho_R_norm', 'rho_R_comb', 'partial_rho_R_norm_given_SPD', 'frac_rows_attn_decreasing']]
              .round(3).to_string(index=False))
        summaries.append(summary.assign(run=r['label'], ckpt=r['ckpt']))
        del graphs, model

    pd.concat(summaries).to_csv(os.path.join(out_dir, 'summary.csv'), index=False)

    # ---- figures
    L = runs[0]['np']['L']
    layers = args.layers or sorted({1, (L + 1) // 2, L})
    for er_key in ('R_norm', 'R_comb'):
        plot_er_vs_attention(runs, er_key, layers, out_dir)
    plot_layer_curves(runs, out_dir)
    for r in runs:
        plot_head_heatmap(r, out_dir)
        plot_example(r, r['example'], out_dir)
    print(f"\nSaved to {out_dir}\n  main figure: er_vs_attention_R_norm.png")


if __name__ == '__main__':
    main()

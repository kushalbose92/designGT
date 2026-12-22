"""
    Plots for the PE-sensitivity results of pe_sensitivity.py (pe_sens.md, section 7).
    Reads <dir>/per_layer_stats.csv and <dir>/distance_profile.csv (+ meta.json for labels).
    One directory: plots of that model, saved into it. Several directories (e.g. vanilla vs
    pe_out): comparison plots, one colour per model.

    Plots (choose with --plots, default all), each saved as PNG and PDF:
        retention  self-retention mean_v S_vv and total influence mean_v sum_u S_vu vs layer,
                   raw (left) and divided by the layer-0 value (right)
        rho        PE share rho = S / (S + F) vs layer, one curve per model (vanilla, pe_out);
                   trained and untrained models together: one panel each (trained | untrained)
        locality   locality ratio mean_v S_vv / sum_u S_vu vs layer
        distance   distance profile: mean S_vu vs hop distance d(u, v), one curve per layer,
                   log y (several directories: one panel per model, shared y axis)
    Error bands: +- 1 standard error over graphs (--band_alpha 0 hides them).
    Legends sit outside the axes (below the panels; distance: right of the panels), so they
    never cover the data. --legend_loc <matplotlib loc> puts them back inside one axis.

    Numerical data (always saved next to the figures, so the plots can be regenerated):
        <plot>_data.csv    the exact plotted series: label, series, x, y, se (one row per point)
        plot_data.json     everything the plots were made from (meta, per-layer stats, distance
                           profile of every model, labels); replot without the result directories:
            python plot_pe_sensitivity.py --data results/ZINC/compare_.../plot_data.json
    --stats preinj uses the pe_out files *_preinj.csv (bare layer output, before the PE is re-added).

    Change the look in STYLE below or from the command line, e.g.
        python plot_pe_sensitivity.py \
            --dirs results/ZINC/GT_LapPE_BN_sparse_vanilla results/ZINC/GT_LapPE_BN_sparse_pe_out \
            --labels "PE at input" "PE after every layer" --fontsize 16 --colors "#1b9e77,#d95f02"
"""
import os, csv, json, argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ----------------------------------------------------------------------------------------
# STYLE: edit here (or override from the command line)
# ----------------------------------------------------------------------------------------
STYLE = dict(
    fontsize=13,                 # axis labels (ticks / legend / title scale with --fontsize)
    title_fontsize=14,
    legend_fontsize=11,
    tick_fontsize=11,
    colors=['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000'],
    linestyles=dict(self='-', total='--', rho='-', rho_self='--', loc='-'),
    markers=dict(self='o', total='s', rho='o', rho_self='s', loc='o'),
    cmap='viridis',              # distance profile: one colour per layer
    linewidth=2.0,
    markersize=5,
    band_alpha=0.18,             # +- standard-error band (0 to hide)
    figsize=(6.0, 4.2),          # one panel; multi-panel figures scale the width
    dpi=300,
    formats=['png', 'pdf'],
    grid=True,
    grid_alpha=0.3,
    legend_loc='outside',        # 'outside' (default) or a matplotlib loc inside the first axis
    title=True,
)

LABEL = dict(self=r'self  $S^{(\ell)}_{vv}$', total=r'total  $\sum_u S^{(\ell)}_{vu}$',
             rho=r'$\rho$  (all $u$)', rho_self=r'$\rho_{\mathrm{self}}$  ($u = v$)',
             loc=r'$S^{(\ell)}_{vv} / \sum_u S^{(\ell)}_{vu}$')
MODEL_LABEL = dict(vanilla='PE at input (vanilla)', pe_out='PE at input + after every layer (pe_out)',
                   lwi='PE in Q, K, V of every layer (lwi)')


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load(d, stats):
    suf = '_preinj' if stats == 'preinj' else ''
    meta = json.load(open(os.path.join(d, 'meta.json')))
    per = read_csv(os.path.join(d, 'per_layer_stats{}.csv'.format(suf)))
    prof = read_csv(os.path.join(d, 'distance_profile{}.csv'.format(suf)))
    return dict(dir=d, meta=meta, per=per, prof=prof)


def default_label(r):
    m = r['meta']
    s = MODEL_LABEL.get(m['model'], m['model'])
    return s + (', untrained' if m.get('untrained') else '')


# ----------------------------------------------------------------------------------------
def style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, fontsize=STYLE['fontsize'])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=STYLE['fontsize'])
    ax.tick_params(labelsize=STYLE['tick_fontsize'])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if STYLE['grid']:
        ax.grid(alpha=STYLE['grid_alpha'])


SERIES = []                      # plotted points of the current figure -> <plot>_data.csv


def line(ax, x, m, se, color, ls, marker, label, model=None, series=None):
    ax.plot(x, m, ls, color=color, marker=marker, lw=STYLE['linewidth'], ms=STYLE['markersize'], label=label)
    for j in range(len(x)):
        SERIES.append(dict(panel=ax.get_title() or '', model=model if model is not None else label,
                           series=series if series is not None else '', x=float(x[j]), y=float(m[j]),
                           se=float(se[j]) if se is not None else float('nan')))
    if STYLE['band_alpha'] > 0 and se is not None and np.isfinite(se).any():
        ax.fill_between(x, m - se, m + se, color=color, alpha=STYLE['band_alpha'], lw=0)


def finish(fig, title, out_stem, legend_rows=0):
    if STYLE['title'] and title:
        fig.suptitle(title, fontsize=STYLE['title_fontsize'])
    fig.tight_layout()
    for fmt in STYLE['formats']:
        fig.savefig(out_stem + '.' + fmt, dpi=STYLE['dpi'], bbox_inches='tight')
    plt.close(fig)
    with open(out_stem + '_data.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['panel', 'model', 'series', 'x', 'y', 'se'])
        w.writeheader()
        for row in SERIES:
            w.writerow({k: ('{:.8g}'.format(v) if isinstance(v, float) else v) for k, v in row.items()})
    SERIES.clear()
    print("saved", out_stem + '.{' + ','.join(STYLE['formats']) + '}  +  ' + os.path.basename(out_stem) + '_data.csv')


def color(i):
    return STYLE['colors'][i % len(STYLE['colors'])]


def legend(fig, axes, res, labels, keys):
    """one legend for the figure: several models -> colour = model, line style = metric
    (one entry each); one model -> one entry per metric. Outside (below) the panels by default."""
    from matplotlib.lines import Line2D
    lw, ms = STYLE['linewidth'], STYLE['markersize']
    if len(res) > 1:
        hs = [Line2D([], [], color=color(i), lw=lw, label=lab) for i, lab in enumerate(labels)]
        if len(keys) > 1:
            hs += [Line2D([], [], color='0.25', ls=STYLE['linestyles'][k], marker=STYLE['markers'][k],
                          lw=lw, ms=ms, label=LABEL.get(k, k)) for k in keys]
    else:
        hs = [Line2D([], [], color=color(j), ls=STYLE['linestyles'][k], marker=STYLE['markers'][k],
                     lw=lw, ms=ms, label=LABEL.get(k, k)) for j, k in enumerate(keys)]
    kw = dict(handles=hs, fontsize=STYLE['legend_fontsize'], frameon=False)
    if STYLE['legend_loc'] != 'outside':
        axes[0].legend(loc=STYLE['legend_loc'], **kw)
        return
    fig.tight_layout()
    ncol = min(len(hs), 2 if len(fig.axes) == 1 else 4)
    bottom = min(ax.get_position().y0 for ax in fig.axes)
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, bottom - 0.16), ncol=ncol, **kw)


def per_layer_plot(res, labels, keys, ylabel, title, out_stem, ylim=None):
    w, h = STYLE['figsize']
    fig, ax = plt.subplots(figsize=(w, h))
    for i, (r, lab) in enumerate(zip(res, labels)):
        p = r['per']
        for kk in keys:
            line(ax, p['layer'], p[kk], p[kk + '_se'], color(i) if len(res) > 1 else color(keys.index(kk)),
                 STYLE['linestyles'][kk], STYLE['markers'][kk], lab, model=lab, series=kk)
    style_axes(ax, r'layer $\ell$', ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    legend(fig, [ax], res, labels, keys)
    finish(fig, title, out_stem)


def plot_rho(res, labels, title, out_stem):
    """rho only (no rho_self): one curve per model. If the models mix trained and untrained,
    one panel per group, so each panel holds the vanilla and the pe_out curve."""
    from matplotlib.lines import Line2D
    groups = sorted({bool(r['meta'].get('untrained')) for r in res})
    w, h = STYLE['figsize']
    fig, axes = plt.subplots(1, len(groups), figsize=(w * (1 if len(groups) == 1 else 0.8) * len(groups), h),
                             sharey=True, squeeze=False)
    axes = axes[0]
    kinds = []                                         # colour = model kind, same in every panel
    for r in res:
        if r['meta']['model'] not in kinds:
            kinds.append(r['meta']['model'])
    for ax, g in zip(axes, groups):
        if len(groups) > 1:
            ax.set_title('untrained' if g else 'trained', fontsize=STYLE['fontsize'])
        for r, lab in zip(res, labels):
            if bool(r['meta'].get('untrained')) != g:
                continue
            p, i = r['per'], kinds.index(r['meta']['model'])
            line(ax, p['layer'], p['rho'], p['rho_se'], color(i), '-', 'o', lab, model=lab, series='rho')
        style_axes(ax, r'layer $\ell$', r'PE share  $\rho = S / (S + F)$' if ax is axes[0] else None)
    names = [MODEL_LABEL.get(k, k) for k in kinds] if len(groups) > 1 else labels
    hs = [Line2D([], [], color=color(i), marker='o', lw=STYLE['linewidth'], ms=STYLE['markersize'], label=n)
          for i, n in enumerate(names)]
    kw = dict(handles=hs, fontsize=STYLE['legend_fontsize'], frameon=False)
    if STYLE['legend_loc'] != 'outside':
        axes[0].legend(loc=STYLE['legend_loc'], **kw)
    else:
        fig.tight_layout()
        bottom = min(ax.get_position().y0 for ax in fig.axes)
        fig.legend(loc='upper center', bbox_to_anchor=(0.5, bottom - 0.16), ncol=min(len(hs), 2), **kw)
    finish(fig, title, out_stem)


def plot_retention(res, labels, title, out_stem):
    w, h = STYLE['figsize']
    fig, axes = plt.subplots(1, 2, figsize=(2 * w, h))
    for j, (ax, norm) in enumerate(zip(axes, ['', '_norm'])):
        for i, (r, lab) in enumerate(zip(res, labels)):
            p = r['per']
            for kk in ('self', 'total'):
                c = color(i) if len(res) > 1 else color(['self', 'total'].index(kk))
                ax.set_title('raw' if not norm else r'normalised by layer 0', fontsize=STYLE['fontsize'])
                line(ax, p['layer'], p[kk + norm], p[kk + norm + '_se'], c,
                     STYLE['linestyles'][kk], STYLE['markers'][kk], lab, model=lab, series=kk + norm)
        style_axes(ax, r'layer $\ell$', r'PE sensitivity $S^{(\ell)}$' if not norm
                   else r'$S^{(\ell)} / S^{(0)}$')
    legend(fig, list(axes), res, labels, ['self', 'total'])
    finish(fig, title, out_stem)


def plot_distance(res, labels, title, out_stem, max_hop=None):
    w, h = STYLE['figsize']
    fig, axes = plt.subplots(1, len(res), figsize=(w * len(res), h), sharey=True, squeeze=False)
    cmap = plt.get_cmap(STYLE['cmap'])
    for ax, r, lab in zip(axes[0], res, labels):
        q = r['prof']
        layers = np.unique(q['layer']).astype(int)
        for l in layers:
            m = (q['layer'] == l) & (q['hop'] >= 0) & (q['mean_S'] > 0)
            if max_hop is not None:
                m &= q['hop'] <= max_hop
            if not m.any():
                continue
            c = cmap(l / max(1, layers.max()))
            if len(res) > 1:
                ax.set_title(lab, fontsize=STYLE['fontsize'])
            line(ax, q['hop'][m], q['mean_S'][m], q['se_S'][m], c, '-', 'o', r'$\ell={}$'.format(l),
                 model=lab, series='layer {}'.format(l))
        ax.set_yscale('log')
        style_axes(ax, r'hop distance $d_G(u,v)$', r'mean $S^{(\ell)}_{vu}$' if ax is axes[0][0] else None)
    hs, ls = axes[0][-1].get_legend_handles_labels()
    kw = dict(fontsize=STYLE['legend_fontsize'], frameon=False, ncol=2 if len(hs) > 8 else 1,
              title=r'layer $\ell$', title_fontsize=STYLE['legend_fontsize'])
    if STYLE['legend_loc'] != 'outside':
        axes[0][-1].legend(hs, ls, loc=STYLE['legend_loc'], **kw)
    else:                                              # right of the last panel
        axes[0][-1].legend(hs, ls, loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0, **kw)
    finish(fig, title, out_stem)


# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', nargs='+', default=None, help='result directories of pe_sensitivity.py')
    ap.add_argument('--data', default=None,
                    help='plot_data.json saved by an earlier run: replot from it (no result directories needed)')
    ap.add_argument('--labels', nargs='+', default=None)
    ap.add_argument('--plots', nargs='+', default=['retention', 'rho', 'locality', 'distance'],
                    choices=['retention', 'rho', 'locality', 'distance'])
    ap.add_argument('--stats', default='post', choices=['post', 'preinj'],
                    help='preinj: pe_out bare layer output (before the PE is added back)')
    ap.add_argument('--out_dir', default=None, help='default: the directory (one) or <dataset>/compare_<...>')
    ap.add_argument('--name', default=None, help='file-name prefix (default: none / compare)')
    ap.add_argument('--max_hop', type=int, default=None)
    # style overrides
    ap.add_argument('--fontsize', type=float); ap.add_argument('--title_fontsize', type=float)
    ap.add_argument('--legend_fontsize', type=float); ap.add_argument('--tick_fontsize', type=float)
    ap.add_argument('--colors', help='comma-separated, one per model')
    ap.add_argument('--cmap'); ap.add_argument('--linewidth', type=float); ap.add_argument('--markersize', type=float)
    ap.add_argument('--band_alpha', type=float); ap.add_argument('--figsize', type=float, nargs=2)
    ap.add_argument('--dpi', type=int); ap.add_argument('--formats', nargs='+')
    ap.add_argument('--legend_loc'); ap.add_argument('--no_title', action='store_true')
    ap.add_argument('--no_grid', action='store_true')
    a = ap.parse_args()

    if a.fontsize:                                     # scale the other sizes unless given
        s = a.fontsize / STYLE['fontsize']
        for kk in ('title_fontsize', 'legend_fontsize', 'tick_fontsize'):
            STYLE[kk] = getattr(a, kk) or STYLE[kk] * s
    for kk in ('fontsize', 'title_fontsize', 'legend_fontsize', 'tick_fontsize', 'cmap', 'linewidth',
               'markersize', 'band_alpha', 'dpi', 'formats', 'legend_loc'):
        if getattr(a, kk) is not None:
            STYLE[kk] = getattr(a, kk)
    if a.colors:
        STYLE['colors'] = a.colors.split(',')
    if a.figsize:
        STYLE['figsize'] = tuple(a.figsize)
    if a.no_title:
        STYLE['title'] = False
    if a.no_grid:
        STYLE['grid'] = False

    if (a.dirs is None) == (a.data is None):
        ap.error('give either --dirs or --data')
    if a.data:
        saved = json.load(open(a.data))
        res = [dict(dir=r['dir'], meta=r['meta'], per={k: np.array(v, dtype=float) for k, v in r['per'].items()},
                    prof={k: np.array(v, dtype=float) for k, v in r['prof'].items()}) for r in saved['models']]
        a.stats = saved['stats']
        labels = a.labels or saved['labels']
        if a.out_dir is None:
            a.out_dir = os.path.dirname(os.path.abspath(a.data))
        if a.name is None:
            a.name = saved.get('name')
    else:
        res = [load(d, a.stats) for d in a.dirs]
        labels = a.labels or [default_label(r) for r in res]
    assert len(labels) == len(res), "one label per directory"
    ds = res[0]['meta']['dataset']
    if a.out_dir is None:
        a.out_dir = a.dirs[0] if len(res) == 1 else os.path.join(
            os.path.dirname(os.path.normpath(a.dirs[0])),
            'compare_' + '_vs_'.join(r['meta']['model'] + ('_untrained' if r['meta'].get('untrained') else '')
                                     for r in res))
    os.makedirs(a.out_dir, exist_ok=True)
    prefix = (a.name + '_') if a.name else ''
    suf = '_preinj' if a.stats == 'preinj' else ''
    stem = lambda p: os.path.join(a.out_dir, prefix + p + suf)
    tail = '  ({}{})'.format(ds, ', layer output before PE re-injection' if a.stats == 'preinj' else '')

    # everything the figures are made from, so they can be regenerated with --data
    tolist = lambda d: {k: [None if not np.isfinite(x) else float(x) for x in v] for k, v in d.items()}
    json.dump(dict(stats=a.stats, name=a.name, labels=labels,
                   models=[dict(dir=r['dir'], meta=r['meta'], per=tolist(r['per']), prof=tolist(r['prof']))
                           for r in res]),
              open(stem('plot_data') + '.json', 'w'), indent=1)

    if 'retention' in a.plots:
        plot_retention(res, labels, 'PE self-retention and total influence' + tail, stem('retention'))
    if 'rho' in a.plots:
        plot_rho(res, labels, 'PE share vs feature share' + tail, stem('rho'))
    if 'locality' in a.plots:
        per_layer_plot(res, labels, ['loc'], r'locality  $S_{vv} / \sum_u S_{vu}$',
                       'Locality ratio' + tail, stem('locality'), ylim=(0, 1.05))
    if 'distance' in a.plots:
        plot_distance(res, labels, 'Distance profile of the PE sensitivity' + tail, stem('distance'), a.max_hop)


if __name__ == '__main__':
    main()

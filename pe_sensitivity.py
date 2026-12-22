"""
    Positional-encoding (PE) sensitivity of a Graph Transformer, following pe_sens.md.

    How much does the hidden representation h_v^(l) of node v after layer l still depend on
    the INPUT positional encodings p (raw LapPE, n x k, before embedding_p)?

        S^(l)_vu = || d h_v^(l) / d p_u ||          (d x k)     PE sensitivity
        F^(l)_vu = || d h_v^(l) / d x_u ||                       feature control
    norm: Frobenius (default) or spectral (--norm spec).
    x_u: the raw node features when they are continuous (CIFAR10: RGB + position); the OUTPUT
    of the feature embedding when they are categorical (ZINC atom types), as in pe_sens.md 4.1.

    Matched dimensions (pe_sens.md 2.1). With the default leaves, S and F are taken w.r.t.
    inputs of different dimension (k-dim raw PE vs d-dim embedded / raw features), so the
    absolute value of rho depends on that choice. Two cases put both leaves in R^d:
      case 1  --pe_leaf embedded --feat_leaf embedded
              S w.r.t. P_u = embedding_p(p_u) and F w.r.t. embedding_h(x_u), both d-dim.
              At layer 0: S_vv = F_vv = ||I_d|| (sqrt(d) Frobenius), so rho^(0) = 1/2.
              Any checkpoint can be analysed this way (no retraining).
      case 2  --pos_enc_dim <hidden_dim> --feat_leaf embedded
              the raw LapPE has k = d from the start (model trained with pos_enc_dim = d);
              S w.r.t. the raw p_u (d x d block), F w.r.t. embedding_h(x_u) (d x d block).
              Graphs with n <= d nodes get zero-padded PE columns (data/*.py).

    Models (how P = embedding_p(p) enters; all other settings equal):
        vanilla : h^(0) = emb(x) + P,   h^(l) = GTLayer_l(h^(l-1))
        pe_out  : h^(0) = emb(x) + P,   h^(l) = GTLayer_l(h^(l-1)) + LN(P)  for l < L,
                  h^(L) = GTLayer_L(h^(L-1))     (layer-normalized PE re-added after every layer but the last)
        lwi     : h^(0) = emb(x),       h^(l) = GTLayer_l(h^(l-1); Q, K, V + P)
    h^(l) is the representation the next layer (or the readout) receives. The model is NOT
    re-implemented: model.forward runs unchanged, hooks capture h^(l) (the input of layer l;
    g.ndata['h'] for l = L), and the PE / features enter as differentiable leaves.
    For pe_out, the sensitivity of the bare Transformer-layer output GTLayer_l(h^(l-1)), before
    the PE is added back, is also reported ("preinj"): since h^(l) = GTLayer_l(.) + LN(P), its
    Jacobian is the one of h^(l) minus d LN(P_v) / d leaf_v on the (v, v) block (1 <= l < L;
    h^(L) has no re-added PE, so preinj = post there).

    Jacobians are exact (reverse mode): the graph is replicated R times in one batch and copy r
    back-propagates one output entry h^(l)_{v_r, i_r}; the forward stops after layer l.

    Statistics per layer (pe_sens.md 3), per graph over the target nodes v, then mean and
    standard error over graphs:
        self     = mean_v S_vv                   total = mean_v sum_u S_vu
        loc      = mean_v S_vv / sum_u S_vu      rho   = mean_v sum_u S_vu / (sum_u S_vu + sum_u F_vu)
        rho_self = mean_v S_vv / (S_vv + F_vv)   self_norm, total_norm: divided by the layer-0 value
        feat_self, feat_total (same for F),  h_norm = mean_v ||h_v||,  h_spread = mean_v ||h_v - mean h||
        distance profile: mean of S_vu over the pairs with d_G(u, v) = r

    Outputs in <out>/<dataset>/<model_name>/:
        per_layer_stats.csv, distance_profile.csv   (+ *_preinj.csv for pe_out)
        S_layer{l}.npy   [G, n_max, n_max]  rows S_vu of the targets, NaN padded (small graphs only)
        raw.npz          all S, F rows, distances and per-graph statistics (for re-analysis)
        meta.json
    Plots: plot_pe_sensitivity.py.   Tests (pe_sens.md 6): test_pe_sensitivity.py

    Usage:
        python pe_sensitivity.py --config ZINC_LapPE_BN.json --model vanilla \
            --ckpt_dir out/ZINC_vanilla_pe_sensitivity/ --num_graphs 1000 --check
        python pe_sensitivity.py --config CIFAR_LapPE_BN.json --model pe_out \
            --ckpt_dir out/CIFAR10_pe_out_pe_sensitivity/ --num_graphs 1000
        python pe_sensitivity.py --config ZINC_LapPE_BN.json --model pe_out --untrained --num_graphs 100
"""
import os, glob, json, time, argparse, csv, importlib, warnings

import numpy as np
import torch
import dgl
from scipy.sparse.csgraph import shortest_path


class DotDict(dict):                                   # needed to unpickle the datasets
    def __init__(self, **kwds):
        self.update(kwds)
        self.__dict__ = self


NETS = {'ZINC': 'molecules_graph_regression',
        'MNIST': 'superpixels_graph_classification',
        'CIFAR10': 'superpixels_graph_classification'}
MODELS = {'vanilla': dict(lwi=False, pe_out=False),
          'pe_out': dict(lwi=False, pe_out=True),
          'lwi': dict(lwi=True, pe_out=False)}


# ----------------------------------------------------------------------------------------
# model / data
# ----------------------------------------------------------------------------------------
def find_checkpoint(ckpt_dir):
    """last epoch of the most recent run under <out_dir>/checkpoints/*/RUN_/epoch_*.pkl"""
    files = glob.glob(os.path.join(ckpt_dir, 'checkpoints', '*', 'RUN_', 'epoch_*.pkl'))
    if not files:
        files = glob.glob(os.path.join(ckpt_dir, '**', 'epoch_*.pkl'), recursive=True)
    if not files:
        raise FileNotFoundError("no epoch_*.pkl under {}".format(ckpt_dir))
    run = max({os.path.dirname(f) for f in files}, key=os.path.getmtime)
    files = [f for f in files if os.path.dirname(f) == run]
    return max(files, key=lambda f: int(os.path.basename(f)[6:-4]))


def build_model(config, model_kind, device, dims, **overrides):
    """dims: num_atom_type / num_bond_type (ZINC) or in_dim / in_dim_edge / n_classes"""
    net_params = dict(config['net_params'])
    net_params.update(device=device, gpu_id=0, batch_size=config['params']['batch_size'],
                      full_graph='False', er=False, eff_res=False, **MODELS[model_kind])
    net_params.update(dims)
    net_params.update(overrides)
    if not net_params['lap_pos_enc']:
        raise ValueError("this script measures the sensitivity to LapPE: use a LapPE config")
    gnn_model = importlib.import_module('nets.{}.load_net'.format(NETS[config['dataset']])).gnn_model
    model = gnn_model(config['model'], net_params).to(device)
    return model, net_params


def data_dims(config, dataset):
    if config['dataset'] == 'ZINC':
        return dict(num_atom_type=dataset.num_atom_type, num_bond_type=dataset.num_bond_type)
    g0 = dataset.train[0][0]                           # as in main_superpixels_graph_classification
    return dict(in_dim=g0.ndata['feat'][0].size(0), in_dim_edge=g0.edata['feat'][0].size(0),
                n_classes=len(np.unique(np.array(dataset.train[:][1]))))


def inputs(g, device, dtype):
    """raw node features, edge features and LapPE of g, as the training loop feeds them
    (no random sign flip: that is only done during training)"""
    x = g.ndata['feat'].to(device)
    if x.is_floating_point():
        x = x.to(dtype)
    e = g.edata['feat'].to(device)
    if e.is_floating_point():
        e = e.to(dtype)
    p = g.ndata['lap_pos_enc'].to(device, dtype=dtype)
    return x, e, p


def structure(g, device):
    """structure-only copy of g (the layers write scratch features into the graph)"""
    src, dst = g.edges()
    return dgl.graph((src, dst), num_nodes=g.number_of_nodes()).to(device)


def replicate(g, R, device):
    """R disjoint copies of g; copy r has nodes r*n .. r*n+n-1 and edges in g's order"""
    n = g.number_of_nodes()
    src, dst = g.edges()
    src, dst = src.to(device), dst.to(device)
    off = (torch.arange(R, device=device) * n)[:, None]
    return dgl.graph(((src[None, :] + off).reshape(-1), (dst[None, :] + off).reshape(-1)),
                     num_nodes=R * n)


def rep(t, R):
    return t.repeat(R, *([1] * (t.dim() - 1)))


# ----------------------------------------------------------------------------------------
# hidden states h^(0..L) of the unmodified model.forward, captured with hooks
# ----------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


def hidden_states(model, g, x, e, p, x_emb=None, p_emb=None, stop_at=None):
    """runs model.forward(g, x, e, p) and returns {l: h^(l)}.
    h^(l), l < L: the input of Transformer layer l (forward pre-hook); h^(L): g.ndata['h'], the
    readout input. x_emb replaces the output of model.embedding_h (embedded feature leaf),
    p_emb the output of model.embedding_p (embedded PE leaf, P = W_p p + b; with pe_out / lwi
    every use of P is this tensor). stop_at = l < L: abort the forward as soon as h^(l) is known."""
    L = len(model.layers)
    H, handles = {}, []
    if x_emb is not None:
        handles.append(model.embedding_h.register_forward_hook(lambda m, i, o: x_emb))
    if p_emb is not None:
        handles.append(model.embedding_p.register_forward_hook(lambda m, i, o: p_emb))
    for l, conv in enumerate(model.layers):
        def pre(m, args, l=l):
            H[l] = args[1]
            if stop_at == l:
                raise _Stop
        handles.append(conv.register_forward_pre_hook(pre))
    try:
        model(g, x, e, p)
        H[L] = g.ndata['h']
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    return H


# ----------------------------------------------------------------------------------------
# exact Jacobians for one graph
# ----------------------------------------------------------------------------------------
def embed_flags(x, pe_leaf, feat_leaf):
    """(embed_p, embed_x): whether the PE / feature leaf is the embedding output"""
    return pe_leaf == 'embedded', (not x.is_floating_point()) or feat_leaf == 'embedded'


def jacobians(model, g, x, e, p, targets, node_budget, device, pe_leaf='raw', feat_leaf='raw'):
    """Jp [L+1, T, d, n, k] = d h^(l)_v / d p   and   Jx [L+1, T, d, n, kx] = d h^(l)_v / d x
    for the target nodes v = targets (index [l, t, i, u, :]), plus h^(0..L) (no grad).
    pe_leaf  'raw': p = raw LapPE (k = pos_enc_dim);  'embedded': P = embedding_p(p) (k = d).
    feat_leaf 'raw': raw features if continuous, else embedding_h(x);  'embedded': embedding_h(x)."""
    L = len(model.layers)
    n = g.number_of_nodes()
    embed_p, embed_x = embed_flags(x, pe_leaf, feat_leaf)
    with torch.no_grad():
        xe = model.embedding_h(x) if embed_x else None
        pe = model.embedding_p(p) if embed_p else None
        H = hidden_states(model, structure(g, device), x, e, p, x_emb=xe, p_emb=pe)
    x0 = xe if embed_x else x
    p0 = pe if embed_p else p
    d, k, kx = H[0].shape[1], p0.shape[1], x0.shape[1]
    T = len(targets)
    tg = torch.as_tensor(targets, device=device)
    Jp = torch.empty(L + 1, T, d, n, k, device=device, dtype=p.dtype)
    Jx = torch.empty(L + 1, T, d, n, kx, device=device, dtype=p.dtype)
    rows = T * d                                       # one output entry (v, i) per copy
    chunk = max(1, node_budget // n)
    for l in range(L + 1):
        for s in range(0, rows, chunk):
            idx = torch.arange(s, min(s + chunk, rows), device=device)
            R = idx.numel()
            pr = rep(p0, R).requires_grad_(True)
            xr = rep(x0, R).requires_grad_(True)
            Hr = hidden_states(model, replicate(g, R, device), rep(x, R) if embed_x else xr,
                               rep(e, R), rep(p, R) if embed_p else pr,
                               x_emb=xr if embed_x else None, p_emb=pr if embed_p else None,
                               stop_at=l if l < L else None)[l]
            t, i = idx // d, idx % d
            out = Hr[torch.arange(R, device=device) * n + tg[t], i].sum()
            gp, gx = torch.autograd.grad(out, (pr, xr), allow_unused=True)
            Jp[l].view(rows, n, k)[idx] = 0 if gp is None else gp.view(R, n, k)
            Jx[l].view(rows, n, kx)[idx] = 0 if gx is None else gx.view(R, n, kx)
    return Jp, Jx, H


def block_norm(J, norm):
    """J [L+1, T, d, n, k] -> [L+1, T, n]: norm of every d x k block"""
    if norm == 'fro':
        return J.pow(2).sum(dim=(2, 4)).sqrt()
    return torch.linalg.matrix_norm(J.permute(0, 1, 3, 2, 4), ord=2)


def matrix_norm(W, norm):
    return W.norm().item() if norm == 'fro' else torch.linalg.matrix_norm(W, ord=2).item()


def pe_direct_path(model, p0, targets, embed_p):
    """pe_out: d LN(P_v) / d (leaf)_v [T, d, k] for the target nodes, the direct path of the
    re-added PE. p0 = the PE leaf (raw p, or P = embedding_p(p) if embed_p)."""
    with torch.enable_grad():
        P = p0 if embed_p else model.embedding_p(p0)
        Pv = P[torch.as_tensor(targets, device=P.device)].detach()
        JLN = torch.func.vmap(torch.func.jacrev(model.pe_out_norm))(Pv)            # [T, d, d]
    if embed_p:
        return JLN.detach()
    return (JLN @ model.embedding_p.weight).detach()                               # [T, d, k]


def remove_pe_path(Jp, Dv, targets):
    """pe_out: Jacobian of the bare layer output GTLayer_l(h^(l-1)) = h^(l) - LN(P), 1 <= l < L
    (h^(L) has no re-added PE). Dv [T, d, k] = d LN(P_v) / d (leaf)_v from pe_direct_path."""
    J = Jp.clone()
    L = Jp.shape[0] - 1
    t = torch.arange(len(targets), device=Jp.device)
    J[1:L, t, :, torch.as_tensor(targets, device=Jp.device), :] -= Dv[:, None]   # index -> [T, L-1, d, k]
    return J


def pick_targets(g, num, rng):
    """all nodes, or `num` nodes stratified by degree (evenly spaced in degree order)"""
    n = g.number_of_nodes()
    if n <= num:
        return np.arange(n)
    deg = g.in_degrees().numpy()
    order = np.lexsort((rng.random(n), deg))
    return np.sort(order[np.linspace(0, n - 1, num).round().astype(int)])


# ----------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------
STAT_KEYS = ['self', 'total', 'loc', 'rho', 'rho_self', 'feat_self', 'feat_total']


def graph_stats(S, F, targets):
    """S, F [L+1, T, n] -> {stat: [L+1]} for one graph (pe_sens.md 3)"""
    t = np.arange(len(targets))
    s_self, f_self = S[:, t, targets], F[:, t, targets]          # [L+1, T]
    s_tot, f_tot = S.sum(2), F.sum(2)
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        loc = np.nanmean(np.where(s_tot > 0, s_self / s_tot, np.nan), 1)
        rho = np.nanmean(np.where(s_tot + f_tot > 0, s_tot / (s_tot + f_tot), np.nan), 1)
        rho_s = np.nanmean(np.where(s_self + f_self > 0, s_self / (s_self + f_self), np.nan), 1)
    return dict(self=s_self.mean(1), total=s_tot.mean(1), loc=loc, rho=rho, rho_self=rho_s,
                feat_self=f_self.mean(1), feat_total=f_tot.mean(1))


def mean_se(a):
    """a [G, ...] -> mean and standard error over graphs (NaN ignored)"""
    a = np.asarray(a, dtype=float)
    c = np.isfinite(a).sum(0)
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        m = np.nanmean(a, 0)
        se = np.where(c > 1, np.nanstd(a, 0, ddof=1) / np.sqrt(np.maximum(c, 1)), np.nan)
    return m, se


def write_stats(path, per_graph, extra):
    """per_layer_stats.csv: layer, self, total, loc, rho, rho_self, self_norm, total_norm,
    feat_self, feat_total, h_norm, h_spread, each with a _se column"""
    cols = {kk: mean_se(v) for kk, v in list(per_graph.items()) + list(extra.items())}
    for kk in ('self', 'total'):
        m, se = cols[kk]
        z = m[0] if m[0] != 0 else np.nan
        cols[kk + '_norm'] = (m / z, se / z)
    order = ['self', 'total', 'loc', 'rho', 'rho_self', 'self_norm', 'total_norm',
             'feat_self', 'feat_total'] + list(extra)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['layer'] + [c for kk in order for c in (kk, kk + '_se')])
        for l in range(len(cols['self'][0])):
            w.writerow([l] + ['{:.6g}'.format(v) for kk in order for v in (cols[kk][0][l], cols[kk][1][l])])


def write_profile(path, rows_S, rows_F, rows_D, L):
    """distance_profile.csv: per graph, mean S over the (v, u) pairs at hop r; then mean / se
    over graphs. hop -1 = unreachable. count = number of pairs over all graphs."""
    hops = sorted(set(np.concatenate([np.unique(D) for D in rows_D]).tolist()))
    hops = [h for h in hops if h >= 0] + ([-1] if -1 in hops else [])
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['layer', 'hop', 'mean_S', 'se_S', 'count', 'n_graphs', 'mean_F', 'se_F'])
        for l in range(L + 1):
            for r in hops:
                ps, pf, cnt = [], [], 0
                for S, F, D in zip(rows_S, rows_F, rows_D):
                    msk = D == r
                    if msk.any():
                        ps.append(S[l][msk].mean()); pf.append(F[l][msk].mean()); cnt += int(msk.sum())
                (ms, ss), (mf, sf) = mean_se(ps), mean_se(pf)
                w.writerow([l, r, '{:.6g}'.format(ms), '{:.6g}'.format(ss), cnt, len(ps),
                            '{:.6g}'.format(mf), '{:.6g}'.format(sf)])


# ----------------------------------------------------------------------------------------
# finite-difference check on a real graph (float64, random direction)
# ----------------------------------------------------------------------------------------
def fd_check(model, g, device, node_budget, pe_leaf='raw', feat_leaf='raw', eps=1e-6):
    m = model.double()
    try:
        x, e, p = inputs(g, device, torch.float64)
        Jp, _, _ = jacobians(m, g, x, e, p, np.arange(g.number_of_nodes()), max(1, node_budget // 2),
                             device, pe_leaf, feat_leaf)
        gs = structure(g, device)
        L = len(m.layers)
        embed_p, _ = embed_flags(x, pe_leaf, feat_leaf)
        with torch.no_grad():
            z = m.embedding_p(p) if embed_p else p                      # the PE leaf
            dp = torch.randn_like(z)
            def Hs(zz):
                H = hidden_states(m, gs, x, e, p, p_emb=zz) if embed_p else hidden_states(m, gs, x, e, zz)
                return torch.stack([H[l] for l in range(L + 1)])
            fd = (Hs(z + eps * dp) - Hs(z - eps * dp)) / (2 * eps)       # [L+1, n, d]
        an = torch.einsum('ltiuk,uk->lti', Jp, dp)
        return ((fd - an).norm() / an.norm()).item()
    finally:
        model.float()


def test_metric(model, dataset, idx, device):
    """MAE (ZINC) or accuracy in % on the given test graphs, with the unmodified model.forward"""
    sub = [dataset.test[i] for i in idx]
    loader = torch.utils.data.DataLoader(sub, batch_size=128, shuffle=False, collate_fn=dataset.collate)
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for bg, y in loader:
            bg = bg.to(device); y = y.to(device)
            x, e, p = inputs(bg, device, torch.float32)
            out = model(bg, x, e, p)
            tot += (out - y).abs().sum().item() if dataset.name == 'ZINC' \
                else 100.0 * (out.argmax(1) == y).sum().item()
            cnt += y.shape[0]
    return tot / cnt


# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='ZINC_LapPE_BN.json')
    ap.add_argument('--model', default='vanilla', choices=list(MODELS),
                    help='how the PE enters; must match the checkpoint')
    ap.add_argument('--ckpt_dir', default=None, help='out_dir of the training run (last epoch of the newest run)')
    ap.add_argument('--checkpoint', default=None, help='explicit checkpoint file')
    ap.add_argument('--untrained', action='store_true', help='randomly initialised model (weights from --seed)')
    ap.add_argument('--split', default='test', choices=['test'])
    ap.add_argument('--num_graphs', type=int, default=100, help='test graphs (fixed random subset, nested)')
    ap.add_argument('--num_target_nodes', type=int, default=200, help='target nodes v per graph')
    ap.add_argument('--norm', default='fro', choices=['fro', 'spec'])
    ap.add_argument('--seed', type=int, default=0, help='graph subset, target nodes, untrained weights')
    ap.add_argument('--out', default='results/', help='results go to <out>/<dataset>/<model_name>/')
    ap.add_argument('--name', default=None, help='model_name (default GT_LapPE_<BN|LN>_sparse_<model>[_untrained])')
    ap.add_argument('--node_budget', type=int, default=None, help='nodes per backward pass')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--check', action='store_true', help='finite-difference check on 3 test graphs')
    ap.add_argument('--pe_leaf', default='raw', choices=['raw', 'embedded'],
                    help='S w.r.t. the raw PE p (k-dim) or the transformed PE P = embedding_p(p) (d-dim); case 1: embedded')
    ap.add_argument('--feat_leaf', default='raw', choices=['raw', 'embedded'],
                    help='F w.r.t. the raw features (embedding output if categorical) or always embedding_h(x) (d-dim)')
    ap.add_argument('--pos_enc_dim', type=int, default=None,
                    help='override the config pos_enc_dim (case 2: = hidden_dim); must match the checkpoint')
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.node_budget is None:
        args.node_budget = int(torch.cuda.get_device_properties(device).total_memory / 2**30 * 4000) \
            if device.type == 'cuda' else 20000

    from data.data import LoadData
    config = json.load(open(os.path.join('configs', args.config)))
    dataset = LoadData(config['dataset'])
    torch.manual_seed(args.seed)
    overrides = {} if args.pos_enc_dim is None else dict(pos_enc_dim=args.pos_enc_dim)
    model, net_params = build_model(config, args.model, device, data_dims(config, dataset), **overrides)
    dataset._add_laplacian_positional_encodings(net_params['pos_enc_dim'])

    ckpt = None
    if not args.untrained:
        ckpt = args.checkpoint or find_checkpoint(args.ckpt_dir)
        model.load_state_dict(torch.load(ckpt, map_location=device))     # strict: same architecture
        print("checkpoint:", ckpt)
    model.eval()                                       # dropout off, BatchNorm running statistics
    for prm in model.parameters():
        prm.requires_grad_(False)

    categorical = config['dataset'] == 'ZINC'
    leaf_tag = ('_Pemb' if args.pe_leaf == 'embedded' else '') + \
               ('_Xemb' if args.feat_leaf == 'embedded' and not categorical else '') + \
               ('_k{}'.format(args.pos_enc_dim) if args.pos_enc_dim is not None else '')
    name = args.name or 'GT_LapPE_{}_sparse_{}{}{}'.format('BN' if net_params['batch_norm'] else 'LN',
                                                           args.model, leaf_tag, '_untrained' if args.untrained else '')
    out_dir = os.path.join(args.out, config['dataset'], name)
    os.makedirs(out_dir, exist_ok=True)

    Tn = len(dataset.test)
    rng = np.random.default_rng(args.seed)
    test_idx = np.sort(rng.permutation(Tn)[:min(args.num_graphs, Tn)])   # 100 graphs are inside the 1000
    G = len(test_idx)
    print("{}  model={}{}  test graphs: {} of {}  norm={}  node_budget={}  out={}".format(
        config['dataset'], args.model, ' (untrained)' if args.untrained else '', G, Tn, args.norm,
        args.node_budget, out_dir))

    metric_name = 'test_mae' if config['dataset'] == 'ZINC' else 'test_acc'
    metric_used = test_metric(model, dataset, test_idx, device)
    metric_all = metric_used if G == Tn else test_metric(model, dataset, np.arange(Tn), device)
    print("{}: {:.4f} on the used graphs, {:.4f} on the whole test set".format(metric_name, metric_used, metric_all))

    if args.check:
        for j in test_idx[:3]:
            print("finite-difference check, test graph {}: rel. error {:.1e}".format(
                j, fd_check(model, dataset.test[j][0], device, args.node_budget,
                            args.pe_leaf, args.feat_leaf)), flush=True)

    W = model.embedding_p.weight.detach()              # (d, k)
    Wleaf = torch.eye(W.shape[0], device=W.device, dtype=W.dtype) if args.pe_leaf == 'embedded' else W
    L = len(model.layers)
    pe_out = args.model == 'pe_out'
    w0 = 0.0 if args.model == 'lwi' else matrix_norm(Wleaf, args.norm)      # expected S^(0)_vv
    per_graph = {kk: np.zeros((G, L + 1)) for kk in STAT_KEYS}
    per_graph_pre = {kk: np.zeros((G, L + 1)) for kk in STAT_KEYS}
    extra = {kk: np.zeros((G, L + 1)) for kk in ('h_norm', 'h_spread')}
    rows_S, rows_F, rows_D, rows_Spre, targets_all, n_nodes = [], [], [], [], [], []
    chk = dict(layer0_self_err=0.0, layer0_offdiag_max=0.0, locality_max=0.0, graphs_nonzero=[0] * (L + 1))
    t0 = time.time()
    for gi, j in enumerate(test_idx):
        g = dataset.test[j][0]
        x, e, p = inputs(g, device, torch.float32)
        tg = pick_targets(g, args.num_target_nodes, rng)
        Jp, Jx, H = jacobians(model, g, x, e, p, tg, args.node_budget, device, args.pe_leaf, args.feat_leaf)
        S = block_norm(Jp, args.norm).cpu().numpy()     # [L+1, T, n]
        F = block_norm(Jx, args.norm).cpu().numpy()
        for kk, v in graph_stats(S, F, tg).items():
            per_graph[kk][gi] = v
        if pe_out:
            Dv = pe_direct_path(model, model.embedding_p(p).detach() if args.pe_leaf == 'embedded' else p,
                                tg, args.pe_leaf == 'embedded')
            Spre = block_norm(remove_pe_path(Jp, Dv, tg), args.norm).cpu().numpy()
            for kk, v in graph_stats(Spre, F, tg).items():
                per_graph_pre[kk][gi] = v
            rows_Spre.append(Spre.astype(np.float32))
        for l in range(L + 1):
            extra['h_norm'][gi, l] = H[l].norm(dim=1).mean().item()
            extra['h_spread'][gi, l] = (H[l] - H[l].mean(0)).norm(dim=1).mean().item()
        D = shortest_path(g.adj_external(scipy_fmt='csr'), directed=False, unweighted=True, indices=tg)
        D = np.where(np.isinf(D), -1, D).astype(np.int16)                  # [T, n]

        # sanity checks (pe_sens.md 6) on every graph
        t = np.arange(len(tg))
        chk['layer0_self_err'] = max(chk['layer0_self_err'], float(np.abs(S[0, t, tg] - w0).max()))
        off = np.ones(S[0].shape, dtype=bool); off[t, tg] = False
        chk['layer0_offdiag_max'] = max(chk['layer0_offdiag_max'], float(S[0][off].max(initial=0)))
        for l in range(L + 1):                         # sparse attention: no sensitivity beyond l hops
            far = (D > l) | (D < 0)
            chk['locality_max'] = max(chk['locality_max'], float(S[l][far].max(initial=0)))
            chk['graphs_nonzero'][l] += int(S[l].max() > 0)

        rows_S.append(S.astype(np.float32)); rows_F.append(F.astype(np.float32)); rows_D.append(D)
        targets_all.append(tg); n_nodes.append(g.number_of_nodes())
        if (gi + 1) % 100 == 0 or gi == G - 1:
            print("  {}/{} graphs  {:.1f}s".format(gi + 1, G, time.time() - t0), flush=True)

    rel0 = chk['layer0_self_err'] / w0 if w0 else chk['layer0_self_err']
    print("check layer 0: max |S_vv - ||dP/dleaf|| | rel. {:.1e},  max S_vu (u != v) = {:.1e}".format(
        rel0, chk['layer0_offdiag_max']))
    print("check locality (sparse attention): max S^(l)_vu with d(u,v) > l = {:.1e}".format(chk['locality_max']))
    print("check detach guard: graphs with S^(l) != 0 per layer:", chk['graphs_nonzero'])
    assert rel0 < 1e-4 and chk['layer0_offdiag_max'] == 0, "layer-0 check failed"
    assert chk['locality_max'] == 0, "locality check failed"
    assert all(c == G for c in chk['graphs_nonzero'][1:]), "S^(l) is identically zero: is the PE detached?"

    write_stats(os.path.join(out_dir, 'per_layer_stats.csv'), per_graph, extra)
    write_profile(os.path.join(out_dir, 'distance_profile.csv'), rows_S, rows_F, rows_D, L)
    if pe_out:
        write_stats(os.path.join(out_dir, 'per_layer_stats_preinj.csv'), per_graph_pre, extra)
        write_profile(os.path.join(out_dir, 'distance_profile_preinj.csv'), rows_Spre, rows_F, rows_D, L)
    nmax = max(n_nodes)
    if nmax <= 64:                                     # S_layer{l}.npy [G, n_max, n_max], NaN padded
        for l in range(L + 1):
            A = np.full((G, nmax, nmax), np.nan, dtype=np.float32)
            for gi, (S, tg) in enumerate(zip(rows_S, targets_all)):
                A[gi, :len(tg), :S.shape[2]] = S[l]
            np.save(os.path.join(out_dir, 'S_layer{}.npy'.format(l)), A)

    n_nodes, n_t = np.array(n_nodes), np.array([len(t) for t in targets_all])
    flat = lambda rows: np.concatenate([r.reshape(-1) for r in rows]) if rows else np.zeros(0, np.float32)
    np.savez_compressed(os.path.join(out_dir, 'raw.npz'),
                        S_flat=flat(rows_S), F_flat=flat(rows_F), D_flat=flat(rows_D),
                        S_preinj_flat=flat(rows_Spre), targets_flat=np.concatenate(targets_all),
                        n_nodes=n_nodes, n_targets=n_t, test_idx=test_idx, layers=np.arange(L + 1),
                        **{'graph_' + kk: v for kk, v in list(per_graph.items()) + list(extra.items())})
    meta = dict(dataset=config['dataset'], config=args.config, model=args.model, name=name,
                checkpoint=ckpt, untrained=args.untrained, seed=args.seed, **MODELS[args.model],
                er=False, full_graph=False, layer_norm=net_params['layer_norm'],
                batch_norm=net_params['batch_norm'], residual=net_params['residual'],
                n_layers=L, hidden_dim=int(W.shape[0]), pos_enc_dim=int(W.shape[1]), norm=args.norm,
                test_graphs_used=int(G), test_graphs_total=int(Tn),
                num_target_nodes=args.num_target_nodes, targets_sampled=bool((n_t < n_nodes).any()),
                **{metric_name + '_used': metric_used, metric_name: metric_all},
                pe_leaf=('transformed PE P = embedding_p(p), d-dim' if args.pe_leaf == 'embedded'
                         else 'raw LapPE p, k = pos_enc_dim'),
                feature_leaf=('output of the atom-type embedding (categorical features)' if categorical
                              else 'output of embedding_h (d-dim)' if args.feat_leaf == 'embedded'
                              else 'raw node features'),
                hidden_state='h^(l): input of layer l+1, or the readout input (after the pe_out addition)',
                checks=chk, raw_layout='S_flat/F_flat: per graph [L+1, T, n]; D_flat: per graph [T, n]')
    json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w'), indent=2)
    print("saved", out_dir)


if __name__ == '__main__':
    main()

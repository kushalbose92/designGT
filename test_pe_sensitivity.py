"""
    Sanity checks of pe_sensitivity.py (pe_sens.md, section 6) on tiny random graphs
    (n = 9, k = 4, d = 8, 2 layers, random weights and BatchNorm statistics), for the ZINC
    (categorical features) and the superpixel (continuous features) Graph Transformer and for
    the three PE models (vanilla, pe_out, lwi):

      1. layer 0:   S^(0)_vv = ||W_p||_F, S^(0)_vu = 0 (u != v)      (0 everywhere for lwi)
      2. finite differences (float64, every coordinate): d h^(l) / d p and d h^(l) / d x
         match the autograd Jacobians (rtol 1e-4); for pe_out also the bare layer output
      3. locality: sparse attention, S^(l)_vu = 0 whenever d_G(u, v) > l
      4. detach guard: S^(l) is not identically zero for l >= 1
      5. determinism: two runs give the same S
      + the hooks do not change model.forward
    Every test runs for three leaf modes (pe_sens.md 2.1):
      spec    raw PE (k = 4),  raw / categorical-embedded features
      case 1  PE leaf = embedding_p(p) (d-dim), feature leaf = embedding_h(x) (d-dim)
      case 2  raw PE with k = d = 8,  feature leaf = embedding_h(x)

    Run:  python test_pe_sensitivity.py            (or pytest test_pe_sensitivity.py)
"""
import json, os, sys
import numpy as np
import torch
import dgl
from scipy.sparse.csgraph import shortest_path

import pe_sensitivity as ps

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DIMS = {'ZINC': dict(num_atom_type=28, num_bond_type=4),
        'CIFAR10': dict(in_dim=5, in_dim_edge=1, n_classes=10)}
CONFIGS = {'ZINC': 'ZINC_LapPE_BN.json', 'CIFAR10': 'CIFAR_LapPE_BN.json'}
TINY = dict(hidden_dim=8, out_dim=8, n_heads=2, L=2, pos_enc_dim=4, dropout=0.0, in_feat_dropout=0.0)
N, K = 9, 4
D_HID = TINY['hidden_dim']
MODES = {'spec': dict(pe_leaf='raw', feat_leaf='raw', k=K),
         'case1': dict(pe_leaf='embedded', feat_leaf='embedded', k=K),
         'case2': dict(pe_leaf='raw', feat_leaf='embedded', k=D_HID)}


def tiny_graph(dataset, seed=0, k=K):
    """path 0-1-...-8 plus one chord (2-6), both directions: distances up to 5 hops"""
    rng = np.random.default_rng(seed)
    und = [(i, i + 1) for i in range(N - 1)] + [(2, 6)]
    src = [a for a, b in und] + [b for a, b in und]
    dst = [b for a, b in und] + [a for a, b in und]
    g = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=N)
    E = g.number_of_edges()
    if dataset == 'ZINC':
        g.ndata['feat'] = torch.as_tensor(rng.integers(0, 28, N))
        g.edata['feat'] = torch.as_tensor(rng.integers(0, 4, E))
    else:
        g.ndata['feat'] = torch.as_tensor(rng.random((N, 5)), dtype=torch.float32)
        g.edata['feat'] = torch.as_tensor(rng.random((E, 1)), dtype=torch.float32)
    g.ndata['lap_pos_enc'] = torch.as_tensor(rng.standard_normal((N, k)), dtype=torch.float32)
    return g


def tiny_model(dataset, kind, dtype=torch.float64, seed=0, k=K):
    config = json.load(open(os.path.join('configs', CONFIGS[dataset])))
    torch.manual_seed(seed)
    model, _ = ps.build_model(config, kind, DEVICE, DIMS[dataset], **dict(TINY, pos_enc_dim=k))
    with torch.no_grad():                              # non-trivial BatchNorm statistics
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.uniform_(-0.5, 0.5); m.running_var.uniform_(0.5, 2.0)
            if isinstance(m, torch.nn.LayerNorm):      # non-trivial affine (pe_out LN(P))
                m.weight.uniform_(0.5, 1.5); m.bias.uniform_(-0.2, 0.2)
    model = model.to(dtype).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


def run(model, g, mode, dtype=torch.float64):
    x, e, p = ps.inputs(g, DEVICE, dtype)
    tg = np.arange(N)
    Jp, Jx, H = ps.jacobians(model, g, x, e, p, tg, node_budget=500, device=DEVICE,
                             pe_leaf=MODES[mode]['pe_leaf'], feat_leaf=MODES[mode]['feat_leaf'])
    return x, e, p, tg, Jp, Jx, H


def cases():
    return [(d, k, m) for d in ('ZINC', 'CIFAR10') for k in ('vanilla', 'pe_out', 'lwi') for m in MODES]


def setup(dataset, kind, mode, dtype=torch.float64):
    k = MODES[mode]['k']
    return tiny_model(dataset, kind, dtype=dtype, k=k), tiny_graph(dataset, k=k)


def leaf_jacobian(model, mode):
    """d P_v / d (PE leaf)_v: W_p (raw) or I_d (embedded)"""
    W = model.embedding_p.weight
    return torch.eye(W.shape[0], dtype=W.dtype, device=W.device) if MODES[mode]['pe_leaf'] == 'embedded' else W


def test_layer0():
    for dataset, kind, mode in cases():
        model, g = setup(dataset, kind, mode)
        *_, Jp, Jx, _ = run(model, g, mode)
        S0 = ps.block_norm(Jp, 'fro')[0]
        w = 0.0 if kind == 'lwi' else leaf_jacobian(model, mode).norm().item()
        diag = torch.diagonal(S0)
        assert torch.allclose(diag, torch.full_like(diag, w), rtol=1e-10, atol=1e-12), (dataset, kind, mode)
        assert (S0 - torch.diag(diag)).abs().max() == 0, (dataset, kind, mode)
        if MODES[mode]['feat_leaf'] == 'embedded':     # F^(0)_vv = ||I_d|| = sqrt(d); same block shape as S
            F0 = torch.diagonal(ps.block_norm(Jx, 'fro')[0])
            assert torch.allclose(F0, torch.full_like(F0, D_HID ** 0.5), rtol=1e-10), (dataset, kind, mode)
            assert Jp.shape[-1] == Jx.shape[-1] == D_HID, (dataset, kind, mode)
            if mode == 'case1' and kind != 'lwi':      # rho^(0) = 1/2
                assert torch.allclose(diag / (diag + F0), torch.full_like(diag, 0.5)), (dataset, kind)


def _fd(fun, z, eps=1e-6):
    """central differences of fun (-> [L+1, n, d]) w.r.t. every entry of z [n, k] -> [L+1, n, d, n, k]"""
    cols = []
    for idx in range(z.numel()):
        dz = torch.zeros_like(z).view(-1); dz[idx] = eps; dz = dz.view_as(z)
        cols.append((fun(z + dz) - fun(z - dz)) / (2 * eps))
    J = torch.stack(cols, -1)                          # [L+1, n, d, n*k]
    return J.view(*J.shape[:3], *z.shape)


def test_finite_differences():
    for dataset, kind, mode in cases():
        model, g = setup(dataset, kind, mode)
        x, e, p, tg, Jp, Jx, _ = run(model, g, mode)
        gs = ps.structure(g, DEVICE)
        L = len(model.layers)
        embed_p, embed_x = ps.embed_flags(x, MODES[mode]['pe_leaf'], MODES[mode]['feat_leaf'])
        with torch.no_grad():
            xe = model.embedding_h(x) if embed_x else None
            pe = model.embedding_p(p) if embed_p else None
            stack = lambda H: torch.stack([H[l] for l in range(L + 1)])
            if embed_p:                                # perturb P = embedding_p(p) everywhere it is used
                p_fun = lambda z: stack(ps.hidden_states(model, gs, x, e, p, x_emb=xe, p_emb=z))
                fd_p = _fd(p_fun, pe)
            else:
                p_fun = lambda pp: stack(ps.hidden_states(model, gs, x, e, pp, x_emb=xe))
                fd_p = _fd(p_fun, p)
            if embed_x:
                fd_x = _fd(lambda z: stack(ps.hidden_states(model, gs, x, e, p, x_emb=z)), xe)
            else:
                fd_x = _fd(lambda z: stack(ps.hidden_states(model, gs, z, e, p)), x)
        for name, an, fd in (('p', Jp, fd_p), ('x', Jx, fd_x)):
            err = ((an - fd).norm() / an.norm()).item()
            assert err < 1e-4, (dataset, kind, mode, name, err)

        if kind == 'pe_out':                           # bare layer output, before the PE is re-added
            def bare(z):
                out = {}
                hs = [c.register_forward_hook(lambda m, a, o, l=l: out.__setitem__(l + 1, o[0]))
                      for l, c in enumerate(model.layers)]
                try:
                    H = ps.hidden_states(model, gs, x, e, p, x_emb=xe, p_emb=z) if embed_p \
                        else ps.hidden_states(model, gs, x, e, z, x_emb=xe)
                finally:
                    for h in hs:
                        h.remove()
                out[0] = H[0]
                return torch.stack([out[l] for l in range(L + 1)])
            with torch.no_grad():
                fd_b = _fd(bare, pe if embed_p else p)
            an_b = ps.remove_pe_path(Jp, ps.pe_direct_path(model, pe if embed_p else p, tg, embed_p), tg)
            err = ((an_b - fd_b).norm() / an_b.norm()).item()
            assert err < 1e-4, (dataset, kind, mode, 'preinj', err)


def test_locality():
    for dataset, kind, mode in cases():
        model, g = setup(dataset, kind, mode)
        *_, Jp, _, _ = run(model, g, mode)
        S = ps.block_norm(Jp, 'fro').cpu().numpy()
        D = shortest_path(g.adj_external(scipy_fmt='csr'), directed=False, unweighted=True)
        for l in range(S.shape[0]):
            assert S[l][D > l].max(initial=0) == 0, (dataset, kind, mode, l)
            if l >= 1:                                 # ... and the l-hop neighbourhood is reached
                assert (S[l][(D <= l)] > 0).mean() > 0.5, (dataset, kind, mode, l)


def test_detach_guard():
    for dataset, kind, mode in cases():
        model, g = setup(dataset, kind, mode)
        *_, Jp, _, _ = run(model, g, mode)
        S = ps.block_norm(Jp, 'fro')
        for l in range(1, S.shape[0]):
            assert S[l].max() > 0, (dataset, kind, mode, l)


def test_determinism():
    for dataset, kind, mode in cases():
        model, g = setup(dataset, kind, mode, dtype=torch.float32)
        S1 = ps.block_norm(run(model, g, mode, torch.float32)[4], 'fro')
        S2 = ps.block_norm(run(model, g, mode, torch.float32)[4], 'fro')
        diff = (S1 - S2).abs().max().item()
        assert diff <= 1e-6 * S1.abs().max().item(), (dataset, kind, mode, diff)


def test_hooks_do_not_change_forward():
    for dataset, kind, mode in cases():
        model, g = setup(dataset, kind, mode)
        x, e, p = ps.inputs(g, DEVICE, torch.float64)
        with torch.no_grad():
            ref = model(ps.structure(g, DEVICE), x, e, p)
            gs = ps.structure(g, DEVICE)
            xe = model.embedding_h(x) if not x.is_floating_point() else None
            H = ps.hidden_states(model, gs, x, e, p, x_emb=xe)
            out = model.MLP_layer(dgl.mean_nodes(gs, 'h')) if model.readout == 'mean' else None
        if out is not None:
            assert torch.allclose(out, ref, rtol=0, atol=1e-12), (dataset, kind)
        assert H[len(model.layers)].shape == (N, TINY['hidden_dim'])


if __name__ == '__main__':
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); print("PASS", name, flush=True)
            except AssertionError as err:
                fails += 1; print("FAIL", name, err, flush=True)
    print("device:", DEVICE)
    sys.exit(1 if fails else 0)

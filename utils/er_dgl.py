"""
    Effective resistance (ER) preprocessing for DGL graph lists, shared by
    data/molecules.py, data/SBMs.py and data/superpixels.py.

    ER is computed ONCE per graph, on the ORIGINAL (sparse) graph, like LapPE / RWPE:
        g.edata['ER']      : R(src, dst) for every edge of g                      [E]
        g.ndata['ER_full'] : (only with full_graph=True) R(i, j) for all j != i,
                             row i in increasing j                             [n, n-1]
    make_full_graph() then just reads g.ndata['ER_full'] (no recomputation), because
    full_graph_edges(n) lists the pairs in exactly that order.
"""
import numpy as np
import torch
import dgl

from utils.effective_resistance import (EXACT_MAX_NODES, effective_resistance_dense_batch,
                                        effective_resistance_pairs)


_FULL_GRAPH_EDGES = {}

def full_graph_edges(n):
    """(src, dst) of all ordered pairs i != j of n nodes, row-major; cached per n"""
    if n not in _FULL_GRAPH_EDGES:
        src, dst = np.nonzero(~np.eye(n, dtype=bool))
        _FULL_GRAPH_EDGES[n] = (torch.from_numpy(src), torch.from_numpy(dst))
    return _FULL_GRAPH_EDGES[n]


def add_effective_resistance(graphs, full_graph=False):
    """
        Adds g.edata['ER'] (and g.ndata['ER_full'] if full_graph) to every graph.
        Exact ER, batched over graphs of equal size; graphs above EXACT_MAX_NODES use the
        near-linear-time Spielman-Srivastava estimate (only on their edges, unless
        full_graph asks for all pairs).
    """
    dense_idx = [i for i, g in enumerate(graphs)
                 if full_graph or g.number_of_nodes() <= EXACT_MAX_NODES]
    Rs = effective_resistance_dense_batch([graphs[i].adj_external(scipy_fmt="csr") for i in dense_idx])
    for i, R in zip(dense_idx, Rs):
        # index in numpy: tiny torch ops start an OpenMP team each, which is very slow
        # on a busy node (~0.3 s per graph measured), numpy indexing is single-threaded
        g = graphs[i]
        u, v = g.edges()
        g.edata['ER'] = torch.from_numpy(R[u.numpy(), v.numpy()])
        if full_graph:
            n = R.shape[0]
            g.ndata['ER_full'] = torch.from_numpy(R[~np.eye(n, dtype=bool)].reshape(n, n - 1))
    dense = set(dense_idx)
    for i, g in enumerate(graphs):                       # large graphs, edges only
        if i not in dense:
            u, v = g.edges()
            g.edata['ER'] = torch.from_numpy(effective_resistance_pairs(
                g.adj_external(scipy_fmt="csr"), u.numpy(), v.numpy())).float()
    return graphs


def full_graph_er(g):
    """ER of every pair of full_graph_edges(n), for make_full_graph(); None if g has no ER"""
    if 'ER_full' in g.ndata:
        return g.ndata['ER_full'].reshape(-1)
    if 'ER' in g.edata:                                  # ER was computed without full_graph
        src, dst = full_graph_edges(g.number_of_nodes())
        return torch.from_numpy(effective_resistance_pairs(
            g.adj_external(scipy_fmt="csr"), src.numpy(), dst.numpy())).float()
    return None

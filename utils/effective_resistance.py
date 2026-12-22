"""
    Effective resistance (ER) utilities.

    Two flavours are provided because they are *different* quantities:

    * combinatorial ER  : R_ij = (e_i - e_j)^T L^+ (e_i - e_j),        L = D - A
                          (what networkx.resistance_distance returns)
    * normalized ER     : R_ij = (e_i - e_j)^T L_n^+ (e_i - e_j),      L_n = I - D^-1/2 A D^-1/2
                          i.e. ||p_i - p_j||^2 for the embedding
                          p = U[:, 1:] / sqrt(lambda[1:]) built from the
                          normalized Laplacian eigenpairs.

    Both are computed from the pseudo-inverse via
        R = diag(L^+) 1^T + 1 diag(L^+)^T - 2 L^+
    For disconnected graphs, pairs in different components get R = inf.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def _to_dense_sym(A):
    if sp.issparse(A):
        A = A.toarray()
    A = np.asarray(A, dtype=np.float64)
    A = ((A + A.T) > 0).astype(np.float64)   # undirected, unweighted
    np.fill_diagonal(A, 0.0)                 # self loops do not change ER
    return A


def _pinv_psd(L, tol=1e-8):
    """Pseudo-inverse of a symmetric PSD matrix (drops near-zero eigenvalues)."""
    w, U = np.linalg.eigh(L)
    inv = np.where(w > tol, 1.0 / np.where(w > tol, w, 1.0), 0.0)
    return (U * inv) @ U.T


def _resistance_from_pinv(Lp):
    d = np.diag(Lp)
    R = d[:, None] + d[None, :] - 2.0 * Lp
    return np.clip(R, 0.0, None)


def effective_resistance_matrices(A):
    """
        A : (n, n) adjacency (dense or scipy sparse) of the ORIGINAL (sparse) graph.
        returns R_comb, R_norm : (n, n) float64 arrays; inf across components.
    """
    A = _to_dense_sym(A)
    n = A.shape[0]
    deg = A.sum(1)

    L = np.diag(deg) - A
    dinv = np.where(deg > 0, deg, 1.0) ** -0.5          # matches .clip(1) ** -0.5 in the PE code
    Ln = np.eye(n) - dinv[:, None] * A * dinv[None, :]

    R_comb = _resistance_from_pinv(_pinv_psd(L))
    R_norm = _resistance_from_pinv(_pinv_psd(Ln))

    ncomp, labels = connected_components(sp.csr_matrix(A), directed=False)
    if ncomp > 1:
        diff = labels[:, None] != labels[None, :]
        R_comb[diff] = np.inf
        R_norm[diff] = np.inf
    return R_comb, R_norm


def combinatorial_effective_resistance(A, finite=True):
    """
        Pairwise combinatorial ER R_ij = (e_i - e_j)^T L^+ (e_i - e_j), L = D - A,
        of the ORIGINAL graph (made undirected/unweighted, self loops dropped).
        Cheaper than effective_resistance_matrices() (one eigendecomposition).

        finite=True : pairs in different components get R = n (number of nodes)
                      instead of inf. For a connected unweighted graph R_ij <= hop
                      distance <= n - 1, so n is a safe "farther than anything" value
                      that keeps the attention bias finite.
        returns (n, n) float64 array.
    """
    A = _to_dense_sym(A)
    n = A.shape[0]
    L = np.diag(A.sum(1)) - A
    R = _resistance_from_pinv(_pinv_psd(L))
    ncomp, labels = connected_components(sp.csr_matrix(A), directed=False)
    if ncomp > 1:
        R[labels[:, None] != labels[None, :]] = float(n) if finite else np.inf
    return R


def shortest_path_matrix(A):
    """Hop distance matrix (inf across components)."""
    from scipy.sparse.csgraph import shortest_path
    return shortest_path(sp.csr_matrix(_to_dense_sym(A)), unweighted=True, directed=False)


# =============================================================================
#  Fast effective resistance for preprocessing (used by the ER attention bias)
# =============================================================================
#  R_ij = L^+_ii + L^+_jj - 2 L^+_ij ,   L = D - A  (combinatorial ER)
#
#  * small graphs (n <= exact_max_nodes): EXACT, without an eigendecomposition.
#      With P = sum_c 1_c 1_c^T / n_c (projector onto the per-component constant
#      vectors), L + P is positive definite and L^+ = (L + P)^-1 - P.
#      Graphs of the same size are stacked and inverted in ONE batched LAPACK call,
#      so the per-graph Python overhead is paid once per size, not once per graph.
#  * large graphs: Spielman-Srivastava random projection. With B the signed
#      edge-node incidence matrix, Q a k x m random +-1/sqrt(k) matrix and
#      Z = L^+ B^T Q^T (n x k):   R_ij ~= ||Z_i - Z_j||^2   (relative error ~eps).
#      Needs one sparse LU of the grounded Laplacian per component and k sparse
#      solves: O(m log n / eps^2) for sparse graphs, never forms an n x n matrix.
#
#  Pairs in different connected components get R = n (finite): for a connected
#  unweighted graph R_ij <= hop distance <= n - 1, so n means "farther than any
#  connected pair" while keeping the attention bias finite.
# =============================================================================
import scipy.sparse.linalg as spla
from threadpoolctl import ThreadpoolController

_TP_CTRL = None

def _single_thread():
    """BLAS limited to 1 thread. The controller (a costly scan of the loaded libraries,
    ~50 ms) is built once and reused, so entering this is cheap."""
    global _TP_CTRL
    if _TP_CTRL is None:
        _TP_CTRL = ThreadpoolController()
    return _TP_CTRL.limit(limits=1)

EXACT_MAX_NODES = 2000


def _sym_csr(A):
    """undirected, unweighted, no self loops (same convention as _to_dense_sym)"""
    A = sp.csr_matrix(A, dtype=np.float64)
    A = ((A + A.T) > 0).astype(np.float64).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A


def _component_projector(labels, ncomp):
    """P = sum_c 1_c 1_c^T / n_c  (dense n x n)"""
    counts = np.bincount(labels, minlength=ncomp).astype(np.float64)
    same = labels[:, None] == labels[None, :]
    return same / counts[labels][:, None]


def _dense_sym(A):
    """dense undirected, unweighted adjacency without self loops (cheap for small graphs)"""
    A = A.toarray() if sp.issparse(A) else np.asarray(A)
    A = ((A + A.T) > 0).astype(np.float64)
    np.fill_diagonal(A, 0.0)
    return A


def _laplacian_pinv_batch(As):
    """exact L^+ for a list of dense symmetric adjacencies of the SAME size n"""
    A = np.stack(As)                                     # (b, n, n)
    n = A.shape[1]
    L = -A
    idx = np.arange(n)
    L[:, idx, idx] = A.sum(2)
    P = np.empty_like(A)
    for k in range(A.shape[0]):
        ncomp, labels = connected_components(sp.csr_matrix(A[k]), directed=False)
        P[k] = _component_projector(labels, ncomp) if ncomp > 1 else 1.0 / n
    # many tiny inverses: a multi-threaded BLAS spends far more time on thread
    # synchronisation than on the arithmetic, so run the batch single-threaded
    with _single_thread():
        Lp = np.linalg.inv(L + P) - P
    return Lp, P


def _resistance_dense(Lp, P, n):
    """R from L^+; pairs in different components (P_ij == 0) get n"""
    d = np.diagonal(Lp, axis1=-2, axis2=-1)
    R = d[..., :, None] + d[..., None, :] - 2.0 * Lp
    R = np.clip(R, 0.0, None)
    R[P == 0] = float(n)
    return R


def _solve_grounded_laplacian(Lg, Y, tol=1e-4, max_pcg_iter=60):
    """
        Solve Lg X = Y (Lg: grounded Laplacian, SPD, sparse; Y: n x k) for all k columns.
        1) block Jacobi-preconditioned CG, vectorised over the k columns: converges in a
           few dozen iterations on well-connected graphs (expanders, social / random graphs),
           where a sparse LU would suffer massive fill-in;
        2) if it will not converge within max_pcg_iter (judged from the rate over the first
           10 iterations; mesh-like / planar graphs: large condition number but little
           fill-in), fall back to one sparse LU, solved single-threaded.
    """
    Lg = Lg.tocsr()
    d = Lg.diagonal()
    X = np.zeros_like(Y)
    R = Y.copy()
    Zp = R / d[:, None]
    P = Zp.copy()
    rz = (R * Zp).sum(0)
    r0 = np.maximum(np.linalg.norm(Y, axis=0), 1e-300)
    rel_prev = 1.0
    for it in range(1, max_pcg_iter + 1):
        AP = Lg @ P
        a = rz / (P * AP).sum(0)
        X += a * P
        R -= a * AP
        rel = (np.linalg.norm(R, axis=0) / r0).max()
        if rel <= tol:
            return X
        # every 10 iterations, extrapolate the recent convergence rate: if CG cannot reach
        # tol within max_pcg_iter, switch to the sparse LU now instead of wasting iterations
        if it % 10 == 0:
            rate = min(rel / rel_prev, 0.999999) ** 0.1
            if it + np.log(tol / rel) / np.log(rate) > max_pcg_iter:
                break
            rel_prev = rel
        Zp = R / d[:, None]
        rz_new = (R * Zp).sum(0)
        P = Zp + (rz_new / rz) * P
        rz = rz_new
    with _single_thread():       # SuperLU multi-RHS solves are slower with many BLAS threads
        return spla.splu(Lg.tocsc()).solve(np.asfortranarray(Y))


def _er_embedding_approx(A, eps=0.5, seed=0):
    """
        Spielman-Srivastava embedding Z (n x k) with R_ij ~= ||Z_i - Z_j||^2 for i, j
        in the same component, plus component labels. A: symmetric csr, no self loops.
    """
    n = A.shape[0]
    ncomp, labels = connected_components(A, directed=False)
    Au = sp.triu(A, k=1).tocoo()
    m = Au.nnz
    k = max(16, int(np.ceil(4.0 * np.log(max(n, 2)) / eps ** 2)))
    rng = np.random.default_rng(seed)
    # Y = B^T Q^T (n x k): signed incidence B^T (n x m, sparse) times random signs
    e = np.arange(m)
    Bt = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[Au.row, Au.col], np.r_[e, e])), shape=(n, m))
    Qt = (rng.integers(0, 2, size=(m, k), dtype=np.int8) * 2 - 1).astype(np.float64) / np.sqrt(k)
    Y = Bt @ Qt
    del Qt
    # solve L Z = Y per component, grounding its first node (Z is then fixed up to a
    # per-component constant, which cancels in Z_i - Z_j)
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    Z = np.zeros((n, k))
    for c in range(ncomp):
        nodes = np.flatnonzero(labels == c)
        if nodes.size < 2:
            continue
        keep = nodes[1:]
        Z[keep] = _solve_grounded_laplacian(L[keep][:, keep], Y[keep])
    return Z, labels


def effective_resistance_pairs(A, src, dst, exact_max_nodes=EXACT_MAX_NODES, eps=0.5, seed=0):
    """
        Combinatorial ER R(src[k], dst[k]) of the graph with adjacency A (any scipy /
        dense format; made undirected and unweighted). Exact for n <= exact_max_nodes,
        Spielman-Srivastava estimate above that. Returns float64 array, len(src).
    """
    src, dst = np.asarray(src), np.asarray(dst)
    n = A.shape[0]
    if n <= exact_max_nodes:
        Lp, P = _laplacian_pinv_batch([_dense_sym(A)])
        return _resistance_dense(Lp[0], P[0], n)[src, dst]
    A = _sym_csr(A)
    Z, labels = _er_embedding_approx(A, eps=eps, seed=seed)
    R = ((Z[src] - Z[dst]) ** 2).sum(1)
    R[labels[src] != labels[dst]] = float(n)
    return R


def effective_resistance_dense_batch(adjs, exact_max_nodes=EXACT_MAX_NODES, eps=0.5, seed=0):
    """
        Full (n x n) ER matrices for a list of graphs (scipy adjacencies). Graphs with
        the same n are solved together in one batched inverse. Graphs larger than
        exact_max_nodes use the approximate embedding (still returns n x n, so only
        call this when all pairs are really needed). Returns a list of float32 arrays.
    """
    with _single_thread():
        return _effective_resistance_dense_batch(adjs, exact_max_nodes, eps, seed)


def _effective_resistance_dense_batch(adjs, exact_max_nodes, eps, seed):
    out = [None] * len(adjs)
    by_size = {}
    for i, A in enumerate(adjs):
        n = A.shape[0]
        if n > exact_max_nodes:
            A = _sym_csr(A)
            Z, labels = _er_embedding_approx(A, eps=eps, seed=seed)
            sq = (Z ** 2).sum(1)
            R = np.clip(sq[:, None] + sq[None, :] - 2.0 * Z @ Z.T, 0.0, None)
            R[labels[:, None] != labels[None, :]] = float(n)
            out[i] = R.astype(np.float32)
        else:
            by_size.setdefault(n, []).append((i, _dense_sym(A)))
    for n, items in by_size.items():
        for s in range(0, len(items), 4096):             # bound the memory of one stack
            chunk = items[s:s + 4096]
            Lp, P = _laplacian_pinv_batch([a for _, a in chunk])
            R = _resistance_dense(Lp, P, n).astype(np.float32)
            for (i, _), r in zip(chunk, R):
                out[i] = r
    return out

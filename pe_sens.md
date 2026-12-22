# Positional-Encoding Sensitivity in Graph Transformers

This README is a specification for implementing a **Jacobian-based measure of how much a node's hidden representation at each layer of a Graph Transformer (GT) still depends on the input positional encodings (PEs)**. The idea is the PE analogue of the over-squashing Jacobian in Topping et al., *Understanding Over-squashing and Bottlenecks on Graphs via Curvature* (ICLR 2022), Lemma 1.

**Hypothesis under test:** positional information fades with depth. The aim is to measure where, how fast and through which mechanism.

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| $n$ | number of nodes in a graph |
| $x_u \in \mathbb{R}^{p_0}$ | input feature of node $u$ |
| $p_u \in \mathbb{R}^{k}$ | positional encoding of node $u$ (LapPE, RWSE, …), **before** any PE encoder |
| $h_u^{(0)} \in \mathbb{R}^{d}$ | input embedding of node $u$ (features + PE combined) |
| $h_v^{(\ell)} \in \mathbb{R}^{d}$ | hidden representation of node $v$ after layer $\ell$, $\ell = 0,\dots,L$ |
| $d_G(u,v)$ | shortest-path distance in the input graph |

Typical input embedding:
$$h_u^{(0)} = W_x x_u + W_p p_u \quad\text{(or concatenation, or } W_x x_u + g(p_u)\text{ with an MLP } g\text{)}.$$

---

## 2. Core quantity

For every layer $\ell$ and every node pair $(v,u)$:

$$
S^{(\ell)}_{vu} \;=\; \Big\| \frac{\partial h_v^{(\ell)}}{\partial p_u} \Big\| , \qquad \frac{\partial h_v^{(\ell)}}{\partial p_u} \in \mathbb{R}^{d \times k}.
$$

- Default norm: **Frobenius**, which is cheap. Optional: spectral (operator 2-norm), which matches the theory.
- The control quantity uses the **features** in place of the PEs:
$$F^{(\ell)}_{vu} = \Big\| \frac{\partial h_v^{(\ell)}}{\partial x_u} \Big\|.$$

### Why the feature control is needed
If the PE enters only through the input embedding, the chain rule gives
$$
\frac{\partial h_v^{(\ell)}}{\partial p_u} = \frac{\partial h_v^{(\ell)}}{\partial h_u^{(0)}}\,W_p ,
\qquad
\frac{\partial h_v^{(\ell)}}{\partial x_u} = \frac{\partial h_v^{(\ell)}}{\partial h_u^{(0)}}\,W_x .
$$
The two Jacobians share the factor $\partial h_v^{(\ell)}/\partial h_u^{(0)}$, which is the over-squashing Jacobian. So the raw value of $S$ mixes "node $u$ influences node $v$" with "*positional* information survives". Only the comparison with $F$ isolates the positional part.

If the PE is **also** used elsewhere (attention bias, re-injection at every layer), autograd captures the extra paths automatically. The identity above then no longer holds, and that is expected.

### 2.1 Matching the dimensions of the PE and feature leaves
$S$ and $F$ are only comparable (in $\rho$) when they are taken with respect to inputs of the **same dimension**. With the raw PE $p_u \in \mathbb{R}^{k}$ and a $d$-dimensional feature leaf, the blocks are $d\times k$ and $d\times d$, so at layer 0 $S^{(0)}_{vv} = \|W_p\|$ while $F^{(0)}_{vv} = \|I_d\|_F = \sqrt d$. The value of $\rho$ is then fixed by the choice of input space, not by the model. Both of the following cases put the two leaves in $\mathbb{R}^d$. Use the feature leaf $e_u = \mathrm{emb}(x_u) \in \mathbb{R}^d$ (the output of the feature embedding) in both cases, also for continuous features.

**Case 1: Jacobian w.r.t. the transformed PE.** Take $S$ with respect to $P_u = W_p p_u + b \in \mathbb{R}^d$, the PE after the PE encoder, which has the same dimension as the features:
$$S^{(\ell)}_{vu} = \Big\|\frac{\partial h_v^{(\ell)}}{\partial P_u}\Big\|,\qquad F^{(\ell)}_{vu} = \Big\|\frac{\partial h_v^{(\ell)}}{\partial e_u}\Big\|,\qquad \text{both } d\times d .$$
If the model re-uses $P$ (re-injection at every layer, Q/K/V injection), every use goes through the same leaf, so autograd still captures all paths. At layer 0, with $h^{(0)} = e + P$: $S^{(0)}_{vv} = F^{(0)}_{vv} = \|I_d\|$, hence $\rho^{(0)} = \tfrac12$. This works on any trained checkpoint, without retraining.

**Case 2: PE dimension equal to the hidden dimension from the start.** Train the model with $k = d$ (e.g. `pos_enc_dim = hidden_dim = 64`) and take $S$ with respect to the raw $p_u \in \mathbb{R}^d$:
$$S^{(\ell)}_{vu} = \Big\|\frac{\partial h_v^{(\ell)}}{\partial p_u}\Big\| \in \mathbb{R}^{d\times d\text{ block}},\qquad F^{(\ell)}_{vu} = \Big\|\frac{\partial h_v^{(\ell)}}{\partial e_u}\Big\|.$$
At layer 0: $S^{(0)}_{vv} = \|W_p\|$ with a square $W_p$, $F^{(0)}_{vv} = \|I_d\|$. Graphs with $n \le d$ nodes have only $n-1$ non-trivial eigenvectors; the remaining PE columns are zero-padded (the Jacobian with respect to them is still defined and equals the matching columns of $W_p$ propagated through the network).

Report both cases next to the default; compare $\rho$ between models and across layers only within the same case.

---

## 3. Summary statistics to report (per layer $\ell$)

Compute all of these from the matrix $S^{(\ell)}$ (and from $F^{(\ell)}$ where noted).

1. **Self-retention (primary metric):**
   $$\text{self}^{(\ell)} = \operatorname{mean}_v\, S^{(\ell)}_{vv}$$
2. **Total PE influence:**
   $$\text{total}^{(\ell)} = \operatorname{mean}_v \sum_u S^{(\ell)}_{vu}$$
3. **Locality ratio:** does $v$ still rely mostly on its *own* PE?
   $$\text{loc}^{(\ell)} = \operatorname{mean}_v \frac{S^{(\ell)}_{vv}}{\sum_u S^{(\ell)}_{vu}}$$
4. **Distance profile:** for each hop distance $r = 0,1,2,\dots$,
   $$\text{prof}^{(\ell)}(r) = \operatorname{mean}_{(v,u):\, d_G(u,v)=r} S^{(\ell)}_{vu}.$$
   A healthy positional signal decays with $r$. A profile that flattens with depth means position is being washed out.
5. **Relative PE share (feature-controlled):**
   $$\rho^{(\ell)} = \operatorname{mean}_v \frac{\sum_u S^{(\ell)}_{vu}}{\sum_u S^{(\ell)}_{vu} + \sum_u F^{(\ell)}_{vu}}$$
   Also report the self-only version, using only the $u=v$ terms.
6. **Normalisation:** report every curve both raw and divided by its value at $\ell=0$, so that the results show *relative* decay.

At $\ell = 0$ with a linear PE embedding: $S^{(0)}_{vv} = \|W_p\|$ and $S^{(0)}_{vu} = 0$ for $u \ne v$.

---

## 4. Implementation plan

Use PyTorch. Adapt to the existing codebase (GraphGPS, Graphormer, SAN, custom). Do not rewrite the model.

### 4.1 Make the PE a differentiable leaf
- Locate the point where the **precomputed** PE tensor (shape `[n, k]`) enters the model, *before* any PE encoder (linear layer, MLP, SignNet, DeepSets…).
- Clone it into a leaf: `P = batch.pe.clone().detach().requires_grad_(True)`. Feed `P` into the model in place of the original. Do the same for features: `X = batch.x.clone().detach().float().requires_grad_(True)`.
- **Search the model code for `.detach()`, `torch.no_grad()` or `.data` applied to the PE** and bypass them for this analysis. Otherwise every Jacobian comes out as zero.
- If node features are categorical (embedding lookup), compute $F$ with respect to the **output of the feature embedding**. Document this choice.

### 4.2 Capture the hidden states of every layer
- Register forward hooks on each GT layer to store $H^{(\ell)}$ (shape `[n, d]`). Also store $H^{(0)}$, the output of the input embedding.
- If a layer returns a PyG `Batch` or a tuple, extract the node-feature tensor.

### 4.3 Evaluation mode
- `model.eval()`: dropout off, BatchNorm uses running statistics. Without this the Jacobians are noisy.
- **LapPE sign ambiguity:** disable random sign flipping at evaluation time and fix the eigenvector signs.

### 4.4 Compute Jacobian rows
For a chosen output node $v$, one row of $S^{(\ell)}$ needs $\partial h_v^{(\ell)}/\partial P \in \mathbb{R}^{d\times n\times k}$.

The recommended approach uses `torch.func` (functional forward plus `jacrev`, or `vjp` + `vmap` over the $d$ output basis vectors):
```python
# f(P) -> list over layers of h_v^{(l)}  (each shape [d])
# jac[l] has shape [d, n, k]
# S[l][v, :] = jac[l].pow(2).sum(dim=(0, 2)).sqrt()   # Frobenius per source node u
```
Fallback: loop over output dimensions $i = 1..d$, call `torch.autograd.grad(H_l[v, i], P, retain_graph=True)`, and stack the results.

- Compute **all layers from one forward pass**: the hooks give every $H^{(\ell)}$ in the same graph.
- Do the same with respect to `X` to get $F^{(\ell)}$.
- **Cost:** about $d$ backward passes per output node $v$. On large graphs, **sample** `num_target_nodes` (default 200) nodes $v$ uniformly, stratified by degree if possible. Rows are exact, and only the set of target nodes is sampled.
- Optional cheaper estimator: compute $\mathbb{E}_z \| z^\top \partial h_v/\partial P\|^2$ with random $z \sim \mathcal{N}(0, I_d)$ (Hutchinson-style). This gives the squared Frobenius norm per $u$ from a few VJPs.

### 4.5 Distances
- Compute all-pairs shortest paths **only for the sampled $v$** (BFS from each $v$) to build the distance profile. Use `networkx` or `scipy.sparse.csgraph`.

### 4.6 Graph-level datasets
- Run per graph, then aggregate: average each statistic over graphs, with a standard error. Default is 100 test graphs.

---

## 5. Optional: compare with the theoretical upper bound (Lemma 1′)

For the GT layer
$$s_{ij} = \tfrac{1}{\sqrt d} h_i^\top W_Q^\top W_K h_j + b_{ij},\quad a_{ij} = \mathrm{softmax}_j(s_{ij}),\quad z_i = \sum_j a_{ij} W_V h_j,\quad h_i^{(\ell+1)} = \phi_\ell(h_i^{(\ell)}, z_i),$$
assume:
- $\|\partial_1\phi_\ell\| \le \alpha_\ell$ and $\|\partial_2\phi_\ell\| \le \alpha'_\ell$;
- $\|h_j^{(\ell)}\| \le R$;
- $\omega_\ell = \|W_V\|$, $\kappa_\ell = \|W_Q^\top W_K\|/\sqrt d$, and $\pi = \|W_p\|$.

Then

$$
\Big\|\frac{\partial h_v^{(L)}}{\partial p_u}\Big\| \le \pi\Big(\prod_{\ell=L-1}^{0}\big(c_\ell I + b_\ell A^{(\ell)}\big)\Big)_{vu},
$$
$$
c_\ell = \alpha_\ell + 2\alpha'_\ell\,\omega_\ell\kappa_\ell R^2,\qquad b_\ell = \alpha'_\ell\,\omega_\ell(1 + 2\kappa_\ell R^2).
$$

Implementation (optional flag `--bound`):
- Hook the attention matrices $A^{(\ell)}$ (`[n, n]`, averaged or summed over heads).
- Take $R$ as the empirical maximum of $\|h_j^{(\ell)}\|$.
- Estimate $\alpha_\ell$ and $\alpha'_\ell$ empirically, as the maximum spectral norm of the respective Jacobians of $\phi_\ell$ over sampled nodes.
- Plot the bound next to the measured $S$. Expect the bound to be loose; it is useful for its **shape**, not its value.

Corollaries worth checking empirically:
- **Uniform attention:** the off-diagonal entries scale like $1/n$, and self-retention is governed by the residual path $\prod_\ell c_\ell$.
- **Relative PE / attention bias:** sensitivity through the logits is gated by $a_{jk}\,(W_V h_k - z_j)$. If representations collapse (over-smoothing), this term goes to 0. As a diagnostic, log the per-layer spread $\operatorname{mean}_j \|h_j^{(\ell)} - \bar h^{(\ell)}\|$.

---

## 6. Sanity checks (write these as tests)

1. **Layer 0:** with a linear PE embedding, $S^{(0)}_{vv} = \|W_p\|_F$ and $S^{(0)}_{vu} = 0$ for $u\neq v$.
2. **Finite differences:** on a tiny random graph ($n \le 10$, $k \le 4$, $d \le 8$), compare the autograd Jacobian with central finite differences in float64 (`rtol=1e-4`).
3. **Locality for message passing only:** with global attention disabled (local MPNN branch only, $\ell$ layers), $S^{(\ell)}_{vu} = 0$ whenever $d_G(u,v) > \ell$.
4. **Detach guard:** assert that $S^{(\ell)}$ is not identically zero for $\ell \ge 1$. If it is, the PE is being detached somewhere.
5. **Determinism:** two runs in eval mode give identical $S$.

---

## 7. Outputs

Save to `results/<dataset>/<model_name>/`:
- `per_layer_stats.csv` with columns `layer, self, total, loc, rho, rho_self, self_norm, total_norm, feat_self, feat_total`, each with a matching `_se` column
- `distance_profile.csv` with columns `layer, hop, mean_S, se_S, count`
- `S_layer{l}.npy`: the raw sampled rows, shape `[num_targets, n]`, for small graphs only
- Plots (matplotlib, PNG + PDF):
  1. self-retention and total influence vs layer, raw and normalised
  2. $\rho$ vs layer (PE share vs feature share)
  3. distance profile: one curve per layer, x = hop distance, log-y
  4. locality ratio vs layer
  5. optional: measured $S$ vs Lemma 1′ bound

---

## 8. CLI

```bash
python pe_sensitivity.py \
  --config <path to model/data config> \
  --checkpoint <path to trained weights> \
  --split test \
  --num_graphs 100 \
  --num_target_nodes 200 \
  --norm fro            # or: spec \
  --with_features       # also compute F (the feature control) \
  --bound               # optional Lemma 1' comparison \
  --seed 0 \
  --out results/
```

Leaf options for §2.1:
```bash
  --pe_leaf raw|embedded     # embedded: S w.r.t. P = embedding_p(p) (case 1)
  --feat_leaf raw|embedded   # embedded: F w.r.t. emb(x), also for continuous features (cases 1, 2)
  --pos_enc_dim 64           # case 2: raw PE dimension = hidden dimension (checkpoint trained with it)
```
Case 1: `--pe_leaf embedded --feat_leaf embedded`. Case 2: `--pos_enc_dim <hidden_dim> --feat_leaf embedded`.

Also run on an **untrained (randomly initialised)** model with the same config. This separates the effect of the architecture from the effect of training.

---

## 9. Experiments to compare

- Depth sweep: $L \in \{2, 4, 8, 16\}$.
- With vs without residual connections. The theory predicts that self-retention fades only without them.
- PE type: LapPE vs RWSE vs a relative/attention-bias PE.
- Global attention vs masked (graph-local) attention vs hybrid (GPS-style MPNN + attention).
- PE injected once at the input vs re-injected at every layer.

---

## 10. Interpretation guide

| Observation | Reading |
|---|---|
| `self` falls, `total` stable, `loc` falls | positional information is **redistributed** across nodes, not lost |
| `self` and `total` both fall | positional information is genuinely **lost** |
| `rho` falls, raw `S` stable | PE is **swamped** by features rather than erased |
| distance profile flattens with depth | **dilution / rank collapse**: $v$ can no longer tell nearby nodes' positions from distant ones |
| decay only in the no-residual model | fading is driven by the **self path**, matching Lemma 1′, Corollary (c) |
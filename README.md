# A Simple and Elegant Design for Graph Transformers

This repository examines **how positional encoding (PE) design choices affect a Graph Transformer (GT)**. It is built on the Graph Transformer of Dwivedi & Bresson ([original repository](https://github.com/graphdeeplearning/graphtransformer)).

It compares:

| Design choice | Options |
|---|---|
| PE type | Laplacian eigenvectors (**LapPE**) vs random-walk landing probabilities (**RWPE**) |
| Where the PE enters | **vanilla** (at the input only) vs **pe_out** (also after every Transformer layer) |
| Normalization | BatchNorm (`*_BN.json`) vs LayerNorm (`*_LN.json`) |
| Attention graph | sparse (graph edges) vs full graph (all node pairs) |

It also measures, with a Jacobian, **how much each layer's hidden features still depend on the input PE** (see [PE-sensitivity analysis](#5-pe-sensitivity-analysis)).

---

## 1. Model variants

The PE `p` (LapPE or RWPE) is first projected to the hidden dimension, `P = embedding_p(p)`.

```
vanilla : h^0 = emb(x) + P,   h^l = GTLayer_l(h^(l-1))

pe_out  : h^0 = emb(x) + P,   h^l = GTLayer_l(h^(l-1)) + LN(P)   for l < L
                              h^L = GTLayer_L(h^(L-1))            (no PE before the readout)
```

- In **pe_out**, the PE re-added after each layer goes through its own LayerNorm (`pe_out_norm`), so it has the same scale as the normalized layer outputs. It is not added after the last layer.
- pe_out is implemented in `nets/{molecules_graph_regression,superpixels_graph_classification,SBMs_node_classification}/graph_transformer_net.py`. The LRGB net (PASCALVOC, COCO) has the vanilla variant only.

Command-line options of `main_*.py` (they override the config):

| Option | Meaning |
|---|---|
| `--pe_out True/False` | the pe_out variant above |
| `--full_graph True/False` | attend over all node pairs instead of the graph edges |
| `--er True/False` | subtract the effective resistance from the attention scores (LapPE only) |
| `--lwi True/False` | add `P` to Q, K and V of every layer instead of to the input (cannot be combined with pe_out) |
| `--pos_enc_dim k` | PE dimension (number of eigenvectors / random-walk steps) |
| `--seed`, `--epochs`, `--out_dir`, ... | as in the original repository |

---

## 2. Datasets and configs

| Dataset | Task | Main script | Configs |
|---|---|---|---|
| ZINC | graph regression | `main_molecules_graph_regression.py` | `ZINC_{LapPE,RWPE}_{BN,LN}.json` |
| MNIST, CIFAR10 | graph classification | `main_superpixels_graph_classification.py` | `{MNIST,CIFAR}_{LapPE,RWPE}_{BN,LN}.json` |
| PATTERN, CLUSTER | node classification | `main_SBMs_node_classification.py` | `{PATTERN,CLUSTER}_{LapPE,RWPE}_{BN,LN}.json` |
| PASCALVOC, COCO | node classification | `main_lrgb_node_classification.py` | `{PASCALVOC,COCO}_{LapPE,RWPE}_Hyperboloid_HGCN.json` |

- Prepared datasets are read from `../datasets/<group>/<NAME>.pkl` (see `data/paths.py`).
- The RWPE configs set `lap_pos_enc: false` and `rw_pos_enc: true`, and save to `out/<DATASET>_sparse_RWPE/`.
- For CIFAR, MNIST, PATTERN and CLUSTER, the RWPE configs also use a different `hidden_dim` (80 vs 64), `pos_enc_dim` and, for PATTERN, `batch_size`. Keep this in mind when comparing LapPE and RWPE.
- Every config caps training at `max_time: 24` hours.

Installation and dataset download: see [docs/01_benchmark_installation.md](./docs/01_benchmark_installation.md) and [docs/02_download_datasets.md](./docs/02_download_datasets.md).

---

## 3. Running the experiments

Each dataset group has a **run script** listing one `python ...` command per run and a **Slurm array job** that runs one of those commands per task. Each run gets its own A100 GPU and a time limit of 1 day 6 h.

| Run script | Job script | Array tasks |
|---|---|---|
| `run_zinc.sh` | `job_zinc.sh` | 8: 0–3 vanilla, 4–7 pe_out |
| `run_superpixels.sh` | `job_superpixels.sh` | 16: 0–3 MNIST vanilla, 4–7 CIFAR vanilla, 8–11 MNIST pe_out, 12–15 CIFAR pe_out |
| `run_sbms.sh` | `job_sbms.sh` | 16: 0–3 PATTERN vanilla, 4–7 CLUSTER vanilla, 8–11 PATTERN pe_out, 12–15 CLUSTER pe_out |
| `run_lrgb.sh` | – | PASCALVOC (COCO commented out) |

Within each block of 4, the runs are: BN sparse, BN full graph, LN sparse, LN full graph. All runs use seed 41.

**Array task N runs the N-th uncommented `python` line of the run script.** Each run script contains both the LapPE and the RWPE runs; the ones that are not commented out are the ones submitted.

```bash
sbatch job_zinc.sh            # 8 ZINC runs
sbatch job_superpixels.sh     # 16 MNIST + CIFAR10 runs
sbatch job_sbms.sh            # 16 PATTERN + CLUSTER runs
```

- **Choosing LapPE or RWPE:** the RWPE runs are currently active and the LapPE runs are commented out. To run LapPE, uncomment the LapPE lines and comment the RWPE lines; the number and order of lines stays the same.
- **Logs:**
  - training: `output/<DATASET>/<name>N_{vanilla,pe_out}.txt` (LapPE) and `<name>N_rwpe_{vanilla,pe_out}.txt` (RWPE)
  - Slurm: `myjob_<jobid>_<task>.out/.err`
- **Checkpoints and results:** `out/<DATASET>_sparse_{LapPE_LN,RWPE}/{checkpoints,results,configs,logs}/`

A single run without Slurm, for example:

```bash
python main_molecules_graph_regression.py --config ZINC_RWPE_BN.json --seed 41 \
    --full_graph False --er False --lwi False --pe_out True
```

---

## 4. Repository layout

| Path | Contents |
|---|---|
| `nets/` | Graph Transformer networks, one folder per task (PE addition, vanilla / pe_out / lwi) |
| `layers/` | multi-head graph attention layers (with and without edge features) |
| `data/` | dataset classes, LapPE / RWPE computation, full graphs, effective resistance |
| `train/` | training and evaluation loops |
| `configs/` | one JSON config per dataset × PE type × normalization |
| `main_*.py` | entry points (parse the config and CLI options, train, test) |
| `run_*.sh`, `job_*.sh` | experiment lists and Slurm array jobs (Section 3) |
| `pe_sensitivity.py`, `plot_pe_sensitivity.py`, `test_pe_sensitivity.py`, `job_pe_sens_*.sh` | PE-sensitivity analysis (Section 5) |
| `pe_sens.md` | specification of the PE-sensitivity measure |
| `results/` | PE-sensitivity results and plots |
| `output/` | training and scoring logs |

---

## 5. PE-sensitivity analysis

The full specification is in [`pe_sens.md`](./pe_sens.md). For node `v`, source node `u` and layer `l`:

- **PE sensitivity:** `S_vu^(l) = || d h_v^(l) / d p_u ||`
- **Feature control:** `F_vu^(l) = || d h_v^(l) / d x_u ||`
- **PE share:** `rho = sum_u S_vu / (sum_u S_vu + sum_u F_vu)`

Jacobians are exact (reverse mode, through the unchanged `model.forward`), so for pe_out every re-added copy of the PE is included.

Per layer, `pe_sensitivity.py` reports self-retention (`S_vv`), total influence, locality, `rho`, the feature controls and the distance profile (mean `S_vu` by hop distance), each with its standard error over graphs. For pe_out it also reports a **preinj** view: the layer output before the PE is re-added.

### Matching the PE and feature dimensions

`rho` compares S and F, so both should be taken with respect to inputs of the same dimension (`pe_sens.md`, Section 2.1):

| Case | Options | PE leaf | Feature leaf |
|---|---|---|---|
| spec | default | raw PE (`k = pos_enc_dim`) | raw features |
| case 1 | `--pe_leaf embedded --feat_leaf embedded` | `P = embedding_p(p)` (d-dim) | `embedding_h(x)` (d-dim) |
| case 2 | `--pos_enc_dim 64 --feat_leaf embedded` | raw PE with `k = d` (model trained with `pos_enc_dim = d`) | `embedding_h(x)` (d-dim) |

In case 1, vanilla gives `rho = 0.5` at every layer by construction, so only the pe_out curve carries information there.

### Commands

```bash
# trained model (checkpoint folder from training) and untrained model (random weights)
python pe_sensitivity.py --config ZINC_LapPE_BN.json --model pe_out \
    --ckpt_dir out/ZINC_pe_out_pe_sensitivity/ --num_graphs 1000 --check
python pe_sensitivity.py --config ZINC_LapPE_BN.json --model pe_out --untrained --num_graphs 100

# plots: one model, or a comparison of several
python plot_pe_sensitivity.py --dirs results/ZINC/GT_LapPE_BN_sparse_vanilla \
                                     results/ZINC/GT_LapPE_BN_sparse_pe_out
# redraw from the saved numbers, without the result folders
python plot_pe_sensitivity.py --data results/ZINC/compare_vanilla_vs_pe_out_spec/plot_data.json

# sanity checks (layer 0, finite differences, locality, detach guard, determinism)
python test_pe_sensitivity.py
```

On Triton, run these through Slurm rather than on the login node:

| Job | What it does |
|---|---|
| `job_pe_sens_train.sh` | trains vanilla and pe_out on ZINC and CIFAR10, with the default `pos_enc_dim` and with `pos_enc_dim 64` |
| `job_pe_sens_scores.sh` | scores the trained and untrained models for spec, case 1 and case 2, and makes the plots |
| `job_pe_sens_untrained.sh` | untrained models only |

All models that are compared should be scored on the same node, because LapPE eigenvector signs can differ between machines.

### Outputs

`results/<DATASET>/GT_LapPE_BN_sparse_<model><case>[_untrained]/` holds one model:
- `meta.json`: run settings, checkpoint, test metric and check results
- `per_layer_stats.csv` and `distance_profile.csv`: the statistics (`*_preinj.csv` for pe_out)
- `S_layer{l}.npy` and `raw.npz`: the raw sensitivities
- `{rho,retention,locality,distance}.{png,pdf}`: the plots

The comparison folders are:
- `compare_vanilla_vs_pe_out_<case>[_untrained]`
- `compare_trained_vs_untrained_<case>`: the `rho` plot has a *trained* and an *untrained* panel

**Every figure saves its numbers** next to it: `<plot>_data.csv` holds the plotted points, and `plot_data.json` holds everything needed to redraw the figure with `--data`. Legends are placed outside the axes.

The pe_out results currently in `results/` were computed before the LayerNorm re-injection and the last-layer rule were added, so they describe the older pe_out (`h^l = GTLayer_l(h^(l-1)) + P` after every layer).

---

## 6. Credits

Based on the Graph Transformer of
**[A Generalization of Transformer Networks to Graphs](https://arxiv.org/abs/2012.09699)**, Vijay Prakash Dwivedi and Xavier Bresson, AAAI'21 Workshop on Deep Learning on Graphs (DLG-AAAI'21), which is itself built on [benchmarking-gnns](https://github.com/graphdeeplearning/benchmarking-gnns).

```
@article{dwivedi2021generalization,
  title={A Generalization of Transformer Networks to Graphs},
  author={Dwivedi, Vijay Prakash and Bresson, Xavier},
  journal={AAAI Workshop on Deep Learning on Graphs: Methods and Applications},
  year={2021}
}
```

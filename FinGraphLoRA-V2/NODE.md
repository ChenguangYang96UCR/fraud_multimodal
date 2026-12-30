# Temporal FinGraphLoRA for Ethereum accounts

## Run the 13 monthly snapshots

Extract the archive next to the existing FinGraphLoRA-ETH directory, alongside data/eth. Use the existing fin_graph environment or install requirements.txt into a fresh Python environment. Both official source files are bundled. No GraphLoRA download is required.

```bash
cd FinGraphLoRA-Node
python -m unittest test_node test_eth test_fin
bash run_node.sh
```

The script requires all months from January 2018 through January 2019. It runs both rolling transfer and frozen-source evaluation. CUDA is selected when available. Add --device cpu to force CPU. The equivalent CLI is

```bash
python -m fin.node --data ../data/eth --start 2018-01 --end 2019-01 \
  --mode both --pretrain 30 --epochs 25 --rank 8 --seed 42 \
  --cache runs/text_cache --out runs/node_13
```

Use a different output directory per run. Existing files with matching names are overwritten. PyTorch loads tensor dictionaries and standard PyG Data with a scoped allowlist. Only use --trusted-pt for verified files if necessary, since it enables unrestricted pickle loading.

## Input assumptions

Each YYYY_mon_continual_graph.pt must contain x of shape [N,4], edge_index of shape [2,E] and y of shape [N] or [N,1]. Labels 0 and 1 mean normal and fraudulent accounts. Use -1 for unknown. Node indices are local to the file. No identity linkage across months is assumed. Monthly snapshots must be generated without future information. Audit any label-dependent sampling and the time range of the aggregates before interpreting performance.

The default text template assumes outgoing ETH, incoming ETH, outgoing count and incoming count in this order. These meanings are inferred from the [MOE-GTL preprocessing](https://github.com/yl3564/MOE-GTL/blob/main/preprocess_data.py) and need verification against the actual exporter. Use --generic for neutral numbered feature descriptions. All four inputs are nonnegative. The default removes loops and symmetrizes edges since all 193 observed April pairs were ordered by node ID. Pass --directed if genuine transaction direction is documented. GAT adds its own self-loops. The input transform is log1p with source-only mean and population standard deviation. Constant columns use unit scale.

## Text and embeddings

English descriptions use only the current node's four numbers, activity pattern and amount balance. They contain no label or ID. This is a second representation of the numeric features, without independent news or investigator evidence. Frozen MiniLM uses attention-mask mean pooling followed by L2 normalization. Encoding unique strings in batches does not fit a vocabulary or statistics on future months. Identical strings share positives in the symmetric alignment loss.

```bash
bash run_node.sh --prepare-only
HF_HUB_OFFLINE=1 bash run_node.sh
```

The first call needs cached sentence-transformers/all-MiniLM-L6-v2 weights, network access or --encoder /path/to/a/local/model. Model weights are not bundled. Alternatively, run preparation on another machine with the same files and transfer runs/text_cache. Keep the encoder identifier unchanged. Delete cached tensors if replacing a model in place. Cache keys cover the encoder identifier and ordered descriptions. --encoder hash provides a separate offline character n-gram baseline. --no-text bypasses the encoder, supplies zeros and disables alignment.

Each runs/text_cache/YYYY-MM.csv stores local node IDs and descriptions. Each corresponding .pt dictionary includes embeddings in node order, encoder and key. Read it with

```python
import torch
data = torch.load("runs/text_cache/2018-04.pt", weights_only=True, map_location="cpu")
print(data["embeddings"].shape)
```

The bundled April cache was generated from the supplied file. To reproduce a single-month source fit without reporting transfer metrics, run

```bash
bash run_node.sh --start 2018-04 --end 2018-04 --source-only --mode rolling --out runs/april
```

## Timing and objectives

1. Pretrain on January with GRACE using 0.05 edge dropout and 0.1 feature dropout. Freeze the GAT backbone, retain the trainable 4-to-64 projector and fit two rank-8 residual attention layers plus fusion and classification heads. Both classes are required in the source.
2. Before scoring a target, compare it with the last fitted snapshot using standardized feature RBF MMD, total variation between degree histograms capped at ten and the absolute difference in mean predicted probabilities under a common unit-gate probe. No drift component reads labels. A sigmoid gate with positive trainable slopes scales both residual branches.
3. Score all accounts using the full month graph and historical class memory. This evaluates month-end account classification. It cannot establish early fraud detection within the month. The frozen arm keeps the source weights and memory fixed while recomputing the gate from each new graph.
4. After evaluation, the rolling arm assumes known labels are available before the next snapshot. If confirmation is delayed, mask unavailable labels or use a separate visibility-aware dataset before claiming deployable results. The final month is held out. --fraction 0.1 samples target supervision with probability 0.1. --shots 5 simulates a class-stratified budget of up to five labels per class after scoring. --fraction 0 still updates unsupervised objectives. The source always uses all known labels.
5. Use class-weighted BCE plus full-graph PPR-weighted five-kernel SMMD against the last fitted projected features, symmetric branch contrast with visible same-class positives, adjacency reconstruction, graph-text contrast, prototype cross-entropy and adapter preservation. Each auxiliary coefficient defaults to 0.1. The source SMMD reference is the initial pretrained projection. PPR adds self-loops and reconstruction uses symmetric adjacency. PPR reweighting can produce a slightly negative SMMD estimate.
6. Normalize the fused 64-dimensional vectors for cosine matching. Add fraud similarity minus normal similarity to the classifier logit. Update the two class centroids after fitting with normalized exponential moving averages (beta 0.8). An absent class retains its old prototype. No target labels enter the bank before scoring. The preservation penalty sums squared Frobenius distances between successive BA products, downweighted by exp(-sum of drift components). It constrains low-rank updates only. The first source fit has no historical penalty or prototype loss.

The [official GraphLoRA](https://github.com/AllminerLab/GraphLoRA/tree/aa9ab3dec32cee143c27fdbf07806d33356690db) GNN and GRACE files are unchanged. The wrapper uses PyG homogeneous low-rank projections, ELU between layers and a drift gate. Its full-graph transfer losses adapt the official GAT path to binary temporal classification. Optional alternative backbones, SVD and random transductive splits are outside this protocol.

## Outputs and controls

Read runs/node_13/comparison.csv first. February is a shared-source check. March through January measure the effect of intervening updates. Positive delta_AP favors rolling transfer. In each arm, monthly.csv includes prevalence, AP, ROC AUC, F1, recall, FPR, precision at K, retrospective recall at up to 1% FPR, drift components, gate and training cutoff. AP and ROC AUC are undefined for single-class windows. K defaults to 20, and the fixed classification threshold defaults to 0.5. Compare AP with the positive fraction. Review low-FPR recall in light of small negative counts. No test threshold is optimized.

metrics.json includes unweighted monthly means over defined metrics, selected training IDs, per-epoch losses and adapter changes. Each YYYY-MM.csv contains account scores and eventual labels. grace.pt stores the pretrained encoder. model_YYYY-MM.pt contains the fitted state including prototypes, source scaler and mapped reference. Checkpoints omit optimizer state. Reproducing a drift score also requires the last fitted graph and matching text cache.

```bash
bash run_node.sh --mode rolling --shots 5 --out runs/five_shot
bash run_node.sh --mode rolling --no-gate --out runs/no_gate
bash run_node.sh --mode rolling --no-memory --out runs/no_memory
bash run_node.sh --mode rolling --preserve 0 --out runs/no_preservation
bash run_node.sh --mode rolling --no-text --out runs/no_text
bash run_node.sh --mode rolling --rec 0 --out runs/no_reconstruction
```

Individual auxiliary weights are --smmd, --gct, --rec, --align, --proto and --preserve. Setting --proto 0 leaves memory-based inference active. Use --no-memory to remove both. Repeat experiments across seeds. The synthetic regression tests exercise chronology and parameter behavior, without estimating real-world performance.

# Ethereum transaction fraud transfer

Run from the extracted directory beside the existing FinGraphLoRA folder. The sibling data directory can stay in place. Use a new output directory for each experiment. Python dependencies are in requirements.txt. Both upstream source files are included. No GraphLoRA download or external text model is needed for the default run.

## Inspect before training

```bash
python -m unittest test_eth test_fin
python -m fin.eth --data ../data/eth --inspect
```

If safe loading fails for a PyG Data object, add --trusted-pt only for files of verified origin. This enables pickle execution. Inspection prints field names, tensor shapes, types and label counts. Shape alone cannot establish fraud semantics.

Monthly filenames follow 2018_jan_continual_graph.pt or 2018_01.pt. Use one homogeneous PyG Data or tensor dictionary per file. The following columns must describe the same transactions in the same order.

* edge_index [2,E] contains directed sender and recipient IDs. Keep repeated transactions. Remove artificial reverse edges and synthetic loops before export.
* edge_y [E] uses 1 for fraudulent transactions, 0 for confirmed normal transactions and -1 for unknown. Alternatives include edge_label, edge_labels, edge_fraud or --label FIELD. Verify that edge_label is fraud, not link existence. Only pass --label y for documented transaction labels. A node label cannot recover an edge label.
* edge_time [E] contains Unix seconds. Choose another field with --time FIELD. By default only UTC timestamps in the filename month are retained, including for cumulative snapshots. Convert milliseconds to seconds first. Equal timestamps use input order, so export in block and transaction order. With strictly disjoint monthly files only, --relative-time accepts relative timestamps and --ordered permits missing timestamps if rows are chronological. The latter uses row distances as gaps.
* amount [E] is a nonnegative value in consistent units. Use --amount FIELD, --amount-col 0 for column zero of edge_attr [E,D], or --unit-amount for an explicit amount ablation.
* --available label_at takes a field of Unix seconds giving label visibility. Negative or missing numerical times are excluded. Only use --assume-month-end if every known label is available by that month end. Labels arriving later are omitted from training without replay. Evaluation uses all eventual known labels.
* --price appends both accounts' price [N,P] rows. Enable only for data known before the first transaction of the month. The model ignores full-month news, node summaries and all other attributes by default.

If the graph stores only account labels, re-export original transaction rows. This example uses illustrative headers. Map them to documented columns and repeat per month. CSV row positions are preserved with zero-based indexing excluding the header. Use --format '%d/%m/%Y %H:%M:%S' for matching UTC strings instead of integer seconds. Blank labels map to -1.

```bash
python -m fin.eth_csv transaction_oct.csv --out ../data/eth_edges/2018_oct_continual_graph.pt \
  --sender From --recipient To --amount Value --time Time --label Fraud --available LabelTime
```

## Run two comparable experiments

These examples assume the default fields plus label_at. Change the data path if using converted files. Omit the month limits to use all recognized files. Missing months are skipped. Add --encoder sentence-transformers/all-MiniLM-L6-v2 to both commands for English behavior embeddings, or provide a local model directory.

```bash
python -m fin.eth --data ../data/eth --source-month 2018-10 --end-month 2018-12 \
  --available label_at --pretrain 3 --epochs 3 --out runs/eth_roll
python -m fin.eth --data ../data/eth --source-month 2018-10 --end-month 2018-12 \
  --available label_at --pretrain 3 --epochs 3 --freeze --out runs/eth_fixed
```

October supplies GRACE pretraining and supervised source training. Both runs score November before any November updates. Only the rolling run learns from November before scoring December. Two months alone cannot measure the benefit of rolling updates. The last window is evaluation only. Use --fraction 0.1 for Bernoulli sampling of mature target labels or --shots 5 for up to five per class after sampling. Source training needs both classes. With --fraction 0 the rolling run still performs unsupervised adaptation. CUDA is selected when available. CPU is supported. GPU reductions can be nondeterministic.

Monthly CSV files contain original edge_row, fraud score and eventual label. Join by filename and edge_row. metrics.json records configuration, per-layer low-rank B matrix changes, supervised counts, training cutoff and per-month metrics. AP and ROC AUC are undefined for a single class. Recall at 1% FPR is a retrospective ROC diagnostic. F1, FPR and recall use --threshold 0.5 by default. Precision at K uses --k 20 or all known labels if fewer. Choose thresholds on earlier validation data. Compare AP with monthly prevalence and report frozen versus rolling on identical transactions. grace_gat.pt contains the pretrained backbone. latest.pt contains the last fitted model including the behavior bank, not optimizer state.

## Model and scope

Each transaction becomes one node of a directed temporal line graph. It receives messages from the last send by its sender, last receipt by its recipient, last same-direction pair transaction and last receipt by its sender. Ten inputs encode log amount, self-transfer, three prior counts and gaps, and receipt presence and gap. Histories restart each month. The model transfers weights and a prototype bank across windows without requiring stable address IDs. Mini-batches gather two predecessor hops, including earlier batches. No future transaction sends a message to an earlier one.

The [GraphLoRA GNN](https://github.com/AllminerLab/GraphLoRA/blob/aa9ab3dec32cee143c27fdbf07806d33356690db/model/GNN_model.py) and [GRACE](https://github.com/AllminerLab/GraphLoRA/blob/aa9ab3dec32cee143c27fdbf07806d33356690db/model/GRACE_model.py) are vendored unchanged. The ETH wrapper routes PyG homogeneous GAT projections through the low-rank factors. The source GAT uses an identity intermediate activation to match GNNLoRA.forward. After GRACE, the two GAT layers stay frozen. Both residual attention layers, the identity-initialized linear projector and FinGraphLoRA heads learn jointly.

The [transfer objectives](https://github.com/AllminerLab/GraphLoRA/blob/main/model/GraphLoRA.py) are adapted to transaction batches. Weighted fraud BCE has coefficient 1. The five auxiliary coefficients default to 0.1 each. Use --smmd, --gct, --rec, --align and --mask to change them. SMMD compares projected features with sampled previous-window inputs (same window during source fit) using five RBF scales and local PPR. GCT contrasts frozen and residual branch outputs with additional mature same-class positives. Reconstruction predicts symmetric local adjacency from class probabilities and skips disconnected batches. PPR uses self-loops. Dense objectives are batch-local, so remote neighbors can contribute to GAT without contributing to reconstruction. The regularizer assumes adjacent transactions often share labels. Test --rec 0 when fraud connects to legitimate activity.

FinGraphLoRA uses graph and rule alignment, variational reconstruction, cross-fold behavior prototypes and top-three prototype interpolation. Each event has one observable rule, with priority self-transfer, repeated pair, prior sender receipt, previous recipient activity, previous sender activity, then initial activity. The default encodes rule IDs as one-hot vectors. MiniLM embeds the same six fixed descriptions. Neither mode supplies independent news or expert annotations. The bank is rebuilt from prior batches during each fitting epoch and refreshed from the fitted month for the next evaluation. There is no separate alignment-only epoch.

This is an edge adaptation of the GAT path, not a reproduction of every upstream setting. It omits alternative backbones, optional SVD and random transductive node splits. The [MOE-GTL preprocessing](https://github.com/yl3564/MOE-GTL/blob/main/preprocess_data.py) samples by label and constructs account targets. Its node scores are not comparable to transaction scores. Use complete monthly transaction populations for prevalence-sensitive evaluation.

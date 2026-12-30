# FinGraphLoRA

For the V2 supervised benchmark, start with [V2.md](V2.md) and `bash run_v2.sh`.

For Ethereum **account** classification use [NODE.md](NODE.md) and `bash run_node.sh`.

For monthly Ethereum transaction fraud prediction, use [the ETH guide](ETH.md) and `python -m fin.eth`. The rest of this README describes the separate `fin.train` CSV experiment.

This repository implements an offline experiment for ranking financial transactions by fraud risk. The [design notes](GraphLoRA_Fraud.md) explain the model. This guide describes the executable implementation, tested on Apple Silicon with Python 3.13 and CPU inference.

The setup script verifies the commit and SHA-256 digest of the [official GraphLoRA source](https://github.com/AllminerLab/GraphLoRA/blob/aa9ab3dec32cee143c27fdbf07806d33356690db/model/GNN_model.py). The model uses both low-rank layers and the initialization of `GATConv_lora.lin_src`. It replaces GAT attention and the node classification loop with undirected temporal message aggregation and transaction classification. The backbone learns from early window A labels. Training omits SMMD, the node homophily penalty, and GRACE weights.

## Run an experiment

The workspace already contains a virtual environment. For a fresh installation, run the commands below. The archive includes the pinned GraphLoRA source in `fin/upstream.py`. Running `python setup_graphlora.py` verifies it offline. If the file is missing, restore it from the archive. Only Python dependencies and English MiniLM weights may require separate downloads. If the weights are cached, set `HF_HUB_OFFLINE=1`. Text encoding runs locally.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python setup_graphlora.py
python -m unittest test_fin -v
python -m fin.train --demo --data data/new --epochs 12 --out runs/new
python -m fin.train --data data/new --epochs 12 --freeze --out runs/new_control
python -m fin.train --data data/new --replay runs/new/AB.pt --window C --out runs/new_replay
```

Use `--demo` once to create two CSV files. It refuses to overwrite existing files. Choose a fresh output directory for each run. The current workspace also includes a sample dataset at `data/example`.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m fin.train --data data/example --epochs 12 --out runs/reproduce
```

## Prepare your data

Point `--data` to a directory containing two UTF-8 CSV files. Use one row per transaction and join fields by transaction ID as of their availability time. Use integer seconds on a common clock, a single currency, nonnegative amounts, and pseudonymous account IDs. Assign consecutive windows A, B, and C by arrival time. Sort by `at`, breaking ties by ingestion order. The 50% and 80% boundaries in A must fall between distinct timestamps. Exclude retrospective investigation findings from the input text.

### concepts.csv

```csv
id,definition,published_at
repeat,repeated payments,0
small,small payments,0
```

Use a unique concept ID, a behavioral definition, and the time when that definition became available.

### events.csv

```csv
id,window,t,at,u,v,amount,text,text_at,verified_at,concepts,fraud,label_at
tx1,A,10,12,a,b,4.20,repeated small transactions,12,28,repeat|small,0,60
tx2,A,15,16,b,c,9.00,,,,,,
```

- **Transactions.** Give each event a unique ID. Use `t` for the event time, `at` for the scoring time, and `u` and `v` for endpoints. Each window starts with an empty graph. Self-loops count once. Parallel transactions remain distinct. Late arrivals cannot see events with later event times.
- **Text and labels.** The optional `text` field is ignored if `text_at` is missing or later than scoring. Set `verified_at` to the later verification time for the text pairing and behavior annotations. Separate concept IDs with a pipe. Identical descriptions count as multiple positives. Normalize synonyms upstream if needed. Record fraud as 0 or 1 and put its confirmation time in `label_at`. Leave unknown outcomes empty. Only supervision available strictly before the cutoff is eligible.
- **Training requirements.** Early, middle, and validation segments in A need confirmed examples from both classes. The middle segment needs verified graph-text pairs and independent support examples. Relational training needs at least three concepts. For other languages, select a compatible bidirectional model with `--encoder`. The encoder uses attention-mask-weighted mean pooling.
- **Prediction.** By default, each transaction uses only its available description. Exact matches to known definitions use their prototypes directly. Other descriptions use the top three semantic neighbors. The default `--sim-threshold 0.5` controls fallback. Use `--alerts` to score every transaction against the same set of definitions published by its scoring time. Neither mode selects queries from ground-truth behavior labels. The fixed encoder embeds each text independently.
- **Time boundaries.** The decision threshold maximizes F1 on A validation data. Offline evaluation includes all confirmed outcomes unless limited by `--audit-cut`. This option leaves the adaptation cutoff unchanged. After scoring B, the pipeline updates the adapters with B labels confirmed before C and rebuilds the bank from verified A training and B examples. If no B labels have matured, or if `--freeze` is set, the prior model and bank remain in use. Evaluation results never feed training.
- **Ablations.** Use `--holdout 3,4` to exclude annotated transactions with those concepts from A training and validation. Related events may still appear in other subgraphs. Use `--mode no-rel` to remove equation (17), `nearest` for one neighbor, or `graph` to disable prototype scores in the classifier. With `--ls 0 --lm 0`, joint training omits auxiliary losses but retains alignment warmup. Defaults are `--rank 8 --batch 64 --epochs 3`, with epochs counted per stage. CUDA is optional.
- **Scope.** The pipeline keeps all snapshots in memory. High-volume accounts can increase memory use significantly. It processes one A/B/C split per run. Prepare separate directories for rolling backtests. Streaming storage, multi-GPU training, and live transaction serving are outside this implementation. Replay requires the same CSVs and text encoder. Post-B checkpoints cannot score B.

## Outputs

`A.pt` and `AB.pt` contain the model, prototype bank, and threshold. `B.csv` and `C.csv` contain per-event scores, the best match, the top-three mean, and a missing-score flag. `metrics.json` records configuration, losses, parameter counts, bank membership, and historical validation AP. Overall and unseen-concept metrics include scikit-learn average precision, ROC-AUC, recall, FPR, F1, precision at K, and maximum retrospective recall at FPR up to 1%. Unseen concepts are relative to the bank used for that window. Some metrics are null for empty or single-class groups.

`first_unseen_fraud_delay` measures seconds from the first unseen fraud to the first correct alert. `alignment` reports linear CKA, neighbor overlap, and graph-to-text Recall@1 with multiple valid matches on up to 1,024 verified pairs. `prototype_cosine` compares reconstructed prototypes with future concept means during evaluation only.

The workspace runs in `runs/transfer` and `runs/control` use the same synthetic dataset, seed 42, and 12 epochs per stage. Both scored AP 0.2678 in B. In C, the updated model and bank scored 0.2324 compared with 0.2338 for the frozen control. These synthetic runs verify the workflow. They do not establish effectiveness on real transactions or justify automated blocking.

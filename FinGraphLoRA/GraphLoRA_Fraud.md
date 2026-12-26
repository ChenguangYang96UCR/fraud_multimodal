# Financial fraud detection with GraphLoRA and graph-text behavior prototypes

This design uses the low-rank graph branch of [GraphLoRA, KDD 2025](https://arxiv.org/pdf/2409.16670) and follows the pretraining and transfer stages of the [official implementation](https://github.com/AllminerLab/GraphLoRA). Equation numbers refer to the four-page proposal. Dimensions, splits, and hyperparameters are starting points for experiments. Validation so far uses synthetic transactions.

## 1. Task and data contract

Score each transaction when it arrives. Learn historical behaviors from A, score B before feedback arrives, and update the model for C only after scoring B. Keep the transaction description, behavior definitions, behavior memberships, and fraud outcome separate. A transaction can exhibit several behaviors, and legitimate transactions can share them.

| Logical table | Required fields | Availability rules |
|---|---|---|
| Events | event_id, account_a, account_b, amount, event_time, available_at, ingestion_seq | Use one currency and IDs only for indexing. Break ties by ingestion order. |
| Descriptions | event_id, text, available_at, verified_pair_id | Only text available at scoring time may enter the model. Verification controls training pairs. |
| Concepts | concept_id, definition, published_at, version | Exclude investigation outcomes. Record publication times for alerts. |
| Memberships | event_id, concept_id, verified_at | Only verified historical memberships may enter support sets. |
| Outcomes | event_id, fraud, label_available_at | Treat unconfirmed outcomes as unknown. |

The [README](README.md) defines the two physical CSVs. Start a fresh graph in each window. For target transaction i, include the current transaction and previously ingested events in that window whose event times do not exceed its timestamp. Select both endpoints and their one-hop neighbors, then retain all visible transactions among those accounts. Preserve parallel transactions. Expand each non-self edge into two messages for undirected aggregation. Count each transaction once per incident account. Construct snapshots incrementally to exclude future neighbors. Frozen parameters still allow the visible history to grow.

Use concepts observable in undirected graphs, such as bursts, multiple counterparties, and repeated small payments. Cross-platform behavior requires a platform attribute. Fan-in and fan-out require a directed extension. If rules generate descriptions from the same graph, report this separately and include a baseline with the same rule features.

## 2. Transaction subgraph encoder

Split A chronologically into 50% backbone pretraining, 30% joint training, and 20% validation. Each boundary also defines a label cutoff. Graphs retain access to the visible prefix of A. Keep support examples separate from queries. Pretrain two edge-aware message-passing layers and a readout with weighted binary cross-entropy on confirmed early transactions, then discard the temporary head. Self-supervised pretraining is an optional comparison when labels are scarce. Fit preprocessing using historical data only.

Node inputs include endpoint membership, transaction count, distinct counterparties, amount statistics, and time since activity. Edge inputs are log-transformed amount and elapsed seconds using log1p, plus a target-edge flag. Map nodes to 128 dimensions. At layer l, aggregate the transaction multiset for node v.

$$
m_v^l = [h_v^l \,\Vert\, \operatorname{mean}_{(u,v,e)} (h_u^l+E_l x_e)] .
$$

Each transaction contributes separately. Node counts retain frequency information. Empty neighborhoods contribute zero. Freeze the base matrix and edge encoder and add the parallel low-rank branch.

$$
h_v^{l+1}=\operatorname{ReLU}(m_v^lW_l + m_v^l B_l A_l),\quad
W_l\in\mathbb R^{256\times128},\ B_l\in\mathbb R^{256\times r},\ A_l\in\mathbb R^{r\times128}.
$$

Initialize B randomly and A to zero so that the initial output matches the backbone. With rank 8, the two adapters contain 6,144 parameters, or 9.375% of the 65,536 base message matrix entries. The readout combines symmetric endpoint features, the graph mean, and target-edge attributes.

$$
H_{G,i}=R([h_u+h_v\,\Vert\,|h_u-h_v|\,\Vert\,\operatorname{mean}_{a\in V_i}h_a\,\Vert\,x_{e_i}])\in\mathbb R^{256}.
$$

R is the pretrained readout. Swapping endpoints leaves its output unchanged. Freeze the text encoder and use its actual output width. Separate two-layer projectors map both modalities to 128 dimensions. The prototype encoder predicts a 64-dimensional mean and positive standard deviation. Use the same language-compatible text encoder version throughout training and deployment.

The main model keeps equation (22) unchanged. Original GraphLoRA feature mapping, SMMD, branch contrast, and node homophily regularization are separate experimental options. An SMMD extension could compare A and B only after B scoring. A contrastive extension could pair frozen and adapted representations of the same transaction. Shared accounts alone do not establish matching fraud labels.

## 3. Graph-text alignment, equations (1)–(9)

Freeze the backbone, adapters, and text encoder. The two projectors produce graph and text vectors. Compute cosine similarities divided by temperature, mask the diagonal with negative infinity, then apply row-wise softmax to obtain P. Compare original and projected neighborhoods within each modality.

$$
R_m=\sum_{l=1}^L\alpha_l\,\operatorname{mean}_i
D_{KL}(P(H_m)^l_{i,:}\Vert P(Z_m)^l_{i,:}).
$$

Use matrix products for powers. Walks of two or more steps may return to their origin. Compare the same examples in the same order, including unpaired examples. A batch of two gives no informative neighborhood gradient. Use at least three distinct examples. Guard against zero vectors and clamp logarithm arguments for numerical stability.

For verified pairs, compute bidirectional cross-entropy on temperature-scaled cross-modal cosine scores. Average negative log probabilities across valid positives for each anchor. Normalize each direction separately and skip anchors without positives. Keep unpaired examples out of the cross-modal negative pool.

$$
L_S=L_{align}+\lambda_G R_G+\lambda_T R_T .
$$

## 4. Historical knowledge bank, equations (10)–(19)

Encode each behavior definition with the shared text projector to obtain w_k. The graph encoder maps projected features to a mean and a softplus standard deviation. Sample latent vectors for reconstruction during training and use the mean for scoring. Average verified support means to obtain p_k. One example may support multiple behaviors. Exclude every query transaction from all support prototypes. For stricter evaluation, group overlapping transaction clusters together.

- **Information retention.** L_ir adds squared reconstruction error to beta times the KL divergence from a standard normal.
- **Prototype consistency.** L_cl applies a temperature-scaled cosine softmax over graph prototypes and averages negative log probabilities over all valid behavior labels. Skip unlabeled queries for this term.
- **Relational alignment.** L_rel compares row distributions of graph and text transition matrix powers using Jensen–Shannon divergence. Use identical concept order. Feature widths may differ. Disable this term with fewer than three concepts.
- **Cross-modal prediction.** L_cm adds the mean squared error between F(p_k) and w_k to eta times L_rel. F is a 64–128–128 MLP. Inference does not invert F.
- **Combined objective.** L_MASK = L_ir + λ₁ L_cl + λ₂ L_cm. MASK follows the proposal's naming.

Recompute prototypes within each training episode and preserve gradients through support encoding. Rebuild the full bank with final weights and version it with the checkpoint. Strictly unseen concepts require excluding relevant examples, descriptions, and definitions from every training phase, including overlapping multi-label cases. The implemented holdout excludes annotated examples. Related structures may remain in background graphs, limiting the claim to unseen concepts.

## 5. Reconstruction, classification, and updates, equations (20)–(22)

The default protocol uses transaction descriptions available at scoring time. The optional alert protocol considers all definitions published by that time for every eligible transaction. Never select a query using its verified behavior membership. Match the training protocol to the expected missingness and noise of the descriptions.

Use historical prototypes for known concepts. For a new description, retrieve the top min(M,K) concepts by cosine similarity and apply a temperature softmax over those neighbors. Combine their structural prototypes using these weights. Skip unreliable matches, missing descriptions, and invalid prototypes. The design allows threshold selection on A validation data. The executable defaults to a fixed similarity threshold of 0.5.

Compare each transaction mean with each available prototype by cosine similarity. Feed the maximum and the mean of the top three scores to the classifier. Average all available scores if fewer than three exist. If no candidate qualifies, set both scores to zero and the missing flag to one.

$$
b_i=\operatorname{MLP}([Z_{G,i}\Vert\mu_i\Vert s_{max}\Vert s_{top3}\Vert m_i]),\qquad
\hat y_i=\operatorname{sigmoid}(b_i).
$$

Train the fraud head with weighted binary cross-entropy on mature labels. Estimate positive weights on training data only. The scores require separate calibration before probabilistic use. Choose the decision threshold on A validation. Simulate missing descriptions in training. An optional extension can hide support concepts from the classifier to simulate reconstruction without adding a loss term.

$$
L_{total}=L_{fraud}+\lambda_S L_S+\lambda_M L_{MASK}.
$$

| Stage | Updated components | Frozen components and constraints |
|---|---|---|
| A pretraining | Backbone, readout, temporary head | Early A only |
| A alignment | Two projectors | Frozen graph encoder, adapters, and text encoder |
| A joint training | Projectors, prototype encoder, decoder, F, fraud head | Freeze graph and text encoders. Average each loss over eligible examples. |
| B scoring | Visible history and logs only | Read-only model, bank, preprocessing, and thresholds |
| After B and before C | Low-rank A and B factors only | Use confirmed labels available before C. Preserve gradients through frozen projectors and classifier. |
| C scoring | Visible history and logs only | Use matching adapter and bank versions. |

Recompute prototypes from historical training supports and verified B examples to prevent coordinate drift. Cache original graph features before adaptation as neighborhood targets. When only outcome labels are available, use applicable fraud and graph-side objectives. If no labels have matured, keep the previous model and bank. Later confirmations may inform retrospective evaluation only. Re-encode original point-in-time snapshots without extending them with newer edges. If historical replay is unavailable, retain the old model and bank as a fallback.

## 6. Experimental settings and acceptance checks

Suggested initial settings are batch 128, rank 8, two scales with weights (0.7, 0.3), three retrieved neighbors, neighborhood and prototype temperatures 0.1, cross-modal temperature 0.07, beta 0.001, graph and text preservation weights 0.1, and remaining loss weights 1. Use learning rates 0.001 for projectors and classifier and 0.0001 for adapters. The CLI defaults to batches of 64. Tune on A only. Track gradient magnitudes and effective support counts.

1. On B, compare graph-only prediction, contrastive alignment, equation (4), historical prototypes, equation (21) without equation (17), the full model, and shuffled concept correspondences. Keep supervision budgets fixed. Measure unseen retrieval, prototype cosine similarity, macro average precision by concept, and recall at a fixed review budget.
2. On C, compare freezing, bank refresh alone, low-rank adaptation with refresh, and full retraining with refresh. Re-encode the same supports after adaptation and add a fixed-support control to distinguish the effect of new labels. Record parameter counts, runtime, and historical performance. B results precede adaptation.
3. Repeat across rolling windows and estimate confidence intervals by time block. Build evaluation prototypes from independent future examples after scoring. Keep retrieval queries out of their own evaluation prototypes. Label alerts as simulated when publication times are unavailable.
4. Check that future events leave earlier inputs unchanged, endpoint swaps preserve scores, parallel edges survive, zero-initialized adapters preserve the backbone, and supports exclude queries. Verify missing-text fallback, historical threshold selection, unchanged parameters during B scoring, and matching checkpoint and bank versions.

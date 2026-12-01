# Stage 2 Technical Guide: Graph Suitability & Tabular Ceilings (RQ1)

**Project:** Updating Graph-Based Intrusion Detectors Under Drift on NetFlow v3  
**Document:** Stage 2 of 7 | **Status:** Pre-Implementation Specification (v1.0)  
**Inputs:** Immutable Stage 1 artifacts (`artifacts/stage1/{dataset_id}/`)  
**Outputs:** Tabular ceilings (`XGBoost`, `RF`, `MLP`, `T4`), `T1`–`T7` suitability audit, reusable graph-builder interface, and the **Frozen Graph + Feature Recipe** consumed by Stages 3–7.

---

## 1. Stage 2 Objectives, Consumed Contract & Split Discipline

Stage 2 directly answers **RQ1**: *On NetFlow v3, which graph constructions (`G1`–`G6`) and feature configurations (`F1`, `F2`, `F6`; `N0`–`N3`) give a GNN a measurable advantage over tabular models on the same flow features once topology (`T3`), engineered host aggregates (`T4`), and IP identity (`T5`) are controlled?*

### 1.1 Consumed Stage 1 Artifacts (Read-Only)
Stage 2 reads strictly from `artifacts/stage1/{dataset_id}/` (using the $K = 5$ cadence artifacts so Period 1 provides sufficient sample diversity for initial graph suitability testing):

| Artifact | Shape | Dtype | Stage 2 Usage |
| :--- | :--- | :--- | :--- |
| `topology.parquet` | $(N, 10)$ | `int64` / `int32` | Graph topology (`src_node_id`, `dst_node_id`, `src_ep_id`, `dst_ep_id`, `dst_service_port`, `t_start_ms`, `t_end_ms`) and `T5` local-ID invariance (`src_node_local_K5`, `dst_node_local_K5`) |
| `labels_and_periods.parquet` | $(N, 7)$ | `int64` / `int16` / `int8` | Targets (`y_bin`, `y_multi`) and strict chronological partitions (`period_K5`, `split_K5`) |
| `X_raw_imputed_K5.npy` | $(N, d_{\text{F1}})$ | `float32` | Input matrix for tree baselines (`XGBoost`, `Random Forest`) and `T4` raw host aggregations |
| `X_scaled_K5.npy` | $(N, d_{\text{F1}})$ | `float32` | Input edge/flow feature matrix $\tilde{\mathbf{X}}$ for `MLP` and all GNN probes |
| `preprocessor_K5.json` | JSON | — | Feature boolean masks (`m_F1`, `m_F2`, `m_F6`, `m_temp`), Period-1 class priors $\boldsymbol{\pi}^{(1)}$, and balanced weights $\mathbf{w}^{(1)}$ |

### 1.2 Chronological Split & Anti-Leakage Discipline
To evaluate static graph suitability under realistic temporal shift *without* touching later continual-learning test periods:

* **Training Split ($\mathcal{I}_{\text{tr}}$):** Period 1 Train (`period_K5 == 1` and `split_K5 == 0`), size $N_{\text{tr}}$.
* **Validation / Model Selection Split ($\mathcal{I}_{\text{val}}$):** Period 1 Val (`period_K5 == 1` and `split_K5 == 1`), size $N_{\text{val}}$. Used for early stopping and hyper-parameter search.
* **Chronological Suitability Test Split ($\mathcal{I}_{\text{te}}$):** Period 2 Full (`period_K5 == 2`), size $N_{\text{te}}$. Strictly unseen during training, preprocessing, and tuning.
* **Quarantined Periods:** Periods $3, 4, 5$ are **never used for model selection** in Stage 2 (reserved for Stages 4–7 continual evaluation). Only unsupervised structural statistics (`T6`) are audited across all $p \in \{1, \dots, 5\}$.
* **Known-Class Evaluation Mask ($\mathcal{Y}_1$):** Because new attack classes may emerge in Period 2 (Scenario `S2`), Stage 2 evaluates both:
  1. **Binary Attack Detection** on all flows in $\mathcal{I}_{\text{te}}$ (`y_bin` $\in \{0, 1\}$, measured by Binary F1, AUPRC, and FPR at $95\%$ recall).
  2. **Known-Class Multi-Class Detection** on flows in $\mathcal{I}_{\text{te}}$ belonging to classes present in $\mathcal{I}_{\text{tr}}$, i.e., $\mathcal{Y}_1 = \operatorname{unique}(\{y_i^{\text{multi}} \mid i \in \mathcal{I}_{\text{tr}}\})$, measured by Macro-F1. This prevents unseen-class emergence from confounding RQ1 graph suitability.
* **Causal Graph Construction Rule:** Training graphs $\mathcal{G}_{\text{tr}}$ contain **only** flows in $\mathcal{I}_{\text{tr}}$. Validation graphs $\mathcal{G}_{\text{val}}$ contain flows in $\mathcal{I}_{\text{tr}} \cup \mathcal{I}_{\text{val}}$ (or strictly $\mathcal{I}_{\text{val}}$ for `G4` windowed graphs), with losses computed strictly on $\mathcal{I}_{\text{val}}$. Test graphs $\mathcal{G}_{\text{te}}$ use strictly causal context up to Period 2, and node-feature scalers (`N1`–`N3`) are fitted **exclusively** on $\mathcal{G}_{\text{tr}}$ nodes.

---

## 2. Tabular Baselines & Engineered-Neighbourhood Control (`T4`)

Before testing any GNN, Stage 2 establishes the non-graph performance ceiling on identical feature masks $F \in \{\text{F1}, \text{F2}, \text{F6}\}$. Let $d_F = \|\mathbf{m}_F\|_1$ be the active feature dimension.

### 2.1 Standard Tabular Baselines (`T2` Reference)
Each model is trained on $\mathcal{I}_{\text{tr}}$, tuned/early-stopped on $\mathcal{I}_{\text{val}}$ (up to 30 trials, frozen afterwards), and evaluated over 5 random seeds on $\mathcal{I}_{\text{te}}$:

| Model | Input Matrix & Shape | Hyper-parameter Grid |
| :--- | :--- | :--- |
| **XGBoost** | $\mathbf{X}_{\text{raw\_imp}}[:, \mathbf{m}_F] \in \mathbb{R}^{N \times d_F}$ | `max_depth` $\in \{4, 6, 8\}$; `n_estimators` $\in \{200, 500\}$; `lr` $\in \{0.05, 0.1\}$; class-weighted sample weights |
| **Random Forest** | $\mathbf{X}_{\text{raw\_imp}}[:, \mathbf{m}_F] \in \mathbb{R}^{N \times d_F}$ | `n_estimators` $= 300$; `max_depth` $\in \{16, 32, \text{None}\}$; `class_weight="balanced_subsample"` |
| **MLP** | $\tilde{\mathbf{X}}[:, \mathbf{m}_F] \in \mathbb{R}^{N \times d_F}$ | Hidden layers $(128, 64)$, BatchNorm, ReLU, Dropout $\in \{0.1, 0.3\}$, `lr` $\in \{10^{-3}, 5 \times 10^{-4}\}$ |

### 2.2 Causal Engineered-Neighbourhood Baseline (`T4`)
A common pitfall in GNN-NIDS studies is comparing a GNN (which sees neighbour flows) against a tabular model (which only sees one isolated flow). Test `T4` eliminates this unfair advantage by giving `XGBoost` **strictly causal per-host rolling neighbourhood aggregates**.

For every flow $i \in \{0, \dots, N-1\}$ with source host $u_i = \text{src\_node\_id}_i$, destination host $v_i = \text{dst\_node\_id}_i$, and start time $t_i = t_{\text{start}, i}$, define the causal outgoing history of $u_i$ and incoming history of $v_i$ over rolling time windows $W \in \{60\text{ s}, 300\text{ s}, 900\text{ s}\}$ ($1, 5, 15$ minutes):

$$\mathcal{H}_{W}^{\text{out}}(u_i, t_i) = \left\{ j < i \;\middle|\; \text{src\_node\_id}_j = u_i \;\land\; t_i - W \le t_j \le t_i \right\}$$

$$\mathcal{H}_{W}^{\text{in}}(v_i, t_i) = \left\{ j < i \;\middle|\; \text{dst\_node\_id}_j = v_i \;\land\; t_i - W \le t_j \le t_i \right\}$$

*(Strict inequality $j < i$ enforces zero self-leakage and zero future-flow leakage.)*

Let $\mathcal{S}_{\text{core}}$ be the 5 core summary flow columns (`IN_BYTES`, `OUT_BYTES`, `IN_PKTS`, `OUT_PKTS`, `FLOW_DURATION_MILLISECONDS`; if evaluating mask `F6`, omit `FLOW_DURATION_MILLISECONDS` so temporal features do not leak into the `F6` ablation). For each host role $r \in \{\text{out}(u_i), \text{in}(v_i)\}$ and each window $W \in \{60\text{ s}, 300\text{ s}, 900\text{ s}\}$, compute the aggregate vector $\mathbf{a}_{i, r, W} \in \mathbb{R}^{3 + 2|\mathcal{S}_{\text{core}}|}$:

1. **Log-count of historical flows:** $\ln\big(1 + |\mathcal{H}_{W}^{r}|\big)$
2. **Unique peer count:** $\ln\big(1 + |\{\text{peer}(j) \mid j \in \mathcal{H}_{W}^{r}\}|\big)$
3. **Unique collapsed destination ports:** $\ln\big(1 + |\{\tilde{q}_j^{\text{dst}} \mid j \in \mathcal{H}_{W}^{r}\}|\big)$
4. **Rolling mean and standard deviation** of each attribute $c \in \mathcal{S}_{\text{core}}$ over $\mathcal{H}_{W}^{r}$ (set to $0$ if $|\mathcal{H}_{W}^{r}| = 0$).

Concatenating across both endpoints and all 3 windows produces the engineered-neighbourhood matrix:

$$\mathbf{X}_{\text{T4}, F} = \Big[\mathbf{X}_{\text{raw\_imp}}[:, \mathbf{m}_F] \;\big\|\; \big\{\mathbf{a}_{i, \text{out}, W}\big\}_{W} \;\big\|\; \big\{\mathbf{a}_{i, \text{in}, W}\big\}_{W}\Big] \in \mathbb{R}^{N \times (d_F + d_{\text{agg}})}$$

where $d_{\text{agg}} = 2 \times 3 \times (3 + 2|\mathcal{S}_{\text{core}}|) = 78$ for `F1`/`F2` (and $66$ for `F6`). `XGBoost` trained on $\mathbf{X}_{\text{T4}, F}$ establishes the strict `T4` ceiling that any GNN must beat.

---

## 3. Formal Specifications & Tensor Shapes of Graph Constructions (`G1`–`G6`)

Every graph builder takes a slice of Stage 1's `topology.parquet` of length $E$ (with flow indices $\mathcal{I} \subseteq \{0, \dots, N-1\}$), the scaled feature matrix $\tilde{\mathbf{X}}[\mathcal{I}, \mathbf{m}_F] \in \mathbb{R}^{E \times d_F}$, and returns a canonical PyTorch Geometric (`PyG`) `Data` or `HeteroData` object containing an explicit `flow_id` tensor of shape $(E,)$ so every prediction and explanation maps deterministically back to Stage 1 rows.

### 3.1 `G1`: Host Multigraph (E-GraphSAGE Style)
* **Nodes ($\mathcal{V}_{\text{G1}}$):** Unique anonymised hosts in $\mathcal{I}$ (`src_node_id`, `dst_node_id`), remapped locally to contiguous indices $\{0, \dots, V - 1\}$.
* **Edges ($\mathcal{E}_{\text{G1}}$):** One directed edge $e_k = (u_k, v_k)$ per flow $k \in \{0, \dots, E-1\}$. To allow bi-directional message passing during neighbourhood aggregation without duplicating target predictions, store directed `edge_index` for target readout and construct reverse message edges internally inside the GNN layer (or store a boolean mask `is_forward`).
* **Tensor Shapes (`PyG Data`):**
  * `x`: $(V, d_N)$ (`float32`) — Node features `N0`–`N3` (Section 4)
  * `edge_index`: $(2, E)$ (`int64`) — Directed `(src, dst)` host indices
  * `edge_attr`: $(E, d_F)$ (`float32`) — Flow features $\tilde{\mathbf{X}}[\mathcal{I}, \mathbf{m}_F]$
  * `y_bin`, `y_multi`, `flow_id`: $(E,)$ — Edge-level targets and Stage 1 alignment keys

### 3.2 `G2`: Endpoint Multigraph
* **Nodes ($\mathcal{V}_{\text{G2}}$):** Unique anonymised `(host, collapsed_port)` endpoints (`src_ep_id`, `dst_ep_id` pre-computed in Stage 1), remapped to $\{0, \dots, V_{\text{ep}} - 1\}$.
* **Edges ($\mathcal{E}_{\text{G2}}$):** One directed edge per flow connecting `src_ep_id` to `dst_ep_id`.
* **Tensor Shapes (`PyG Data`):** Identical schema to `G1`, with $V_{\text{ep}} \ge V$.

### 3.3 `G3`: Flow Co-Endpoint Graph (Line-Graph Variant)
* **Nodes ($\mathcal{V}_{\text{G3}}$):** Flows themselves ($V_{\text{G3}} = E$). Node feature matrix is directly $\mathbf{X}_{\text{G3}} = \tilde{\mathbf{X}}[\mathcal{I}, \mathbf{m}_F] \in \mathbb{R}^{E \times d_F}$.
* **Edges ($\mathcal{E}_{\text{G3}}$):** Connect flow $i$ and flow $j$ ($i < j$) if they share at least one host endpoint ($\{u_i, v_i\} \cap \{u_j, v_j\} \ne \emptyset$) and occur within temporal gap $\Delta \in \{60\text{ s}, 300\text{ s}\}$:
  $$(i, j) \in \mathcal{E}_{\text{G3}} \iff \{u_i, v_i\} \cap \{u_j, v_j\} \ne \emptyset \;\land\; 0 \le t_j^{\text{start}} - t_i^{\text{start}} \le \Delta$$
* **Anti-Clique Degree Guard ($k_{\max}$):** High-degree servers (e.g., DNS/HTTP servers receiving $10^4$ flows in 60 seconds) would generate $\binom{10^4}{2} \approx 5 \times 10^7$ flow-to-flow edges, causing immediate OOM. To guarantee $O(E \cdot k_{\max})$ memory and strictly causal flow linking, each flow $j$ connects **only** to the $k_{\max} = 20$ most recent prior flows $i < j$ sharing its source or destination host within $\Delta$.
* **Edge Attribute ($\mathbf{e}_{ij}$):** Scalar log time gap $\ln(1 + (t_j^{\text{start}} - t_i^{\text{start}})) \in \mathbb{R}^{1}$ plus binary relation indicators $[\mathbb{I}(u_i = u_j), \mathbb{I}(v_i = v_j), \mathbb{I}(v_i = u_j), \mathbb{I}(u_i = v_j)] \in \{0, 1\}^{4}$, yielding `edge_attr` of shape $(E_{\text{G3}}, 5)$.
* **Tensor Shapes (`PyG Data`):**
  * `x`: $(E, d_F)$ (`float32`)
  * `edge_index`: $(2, E_{\text{G3}})$ (`int64`), where $E_{\text{G3}} \le 2 k_{\max} E$
  * `edge_attr`: $(E_{\text{G3}}, 5)$ (`float32`)
  * `y_bin`, `y_multi`, `flow_id`: $(E,)$ — Node-level targets aligned 1-to-1 with flows

### 3.4 `G4`: Windowed Host Graph
* **Operation:** Partition the chronological slice $\mathcal{I}$ into non-overlapping tumbling windows of duration $\Delta \in \{60\text{ s}, 300\text{ s}, 900\text{ s}\}$ ($1, 5, 15$ minutes):
  $$w(k) = \left\lfloor \frac{t_k^{\text{start}} - t_{\min}^{\text{start}}}{\Delta} \right\rfloor$$
* **Structure:** Within each non-empty window $w$, build an isolated host multigraph $\mathcal{G}_{w} = (\mathcal{V}_w, \mathcal{E}_w)$ identically to `G1`, recomputing node features `N0`–`N3` strictly from $\mathcal{E}_w$.
* **Batching / Tensor Shapes:** Stored as a disjoint union (`PyG Batch` / list of `Data` objects) with total nodes $\sum_w |\mathcal{V}_w|$ and total edges $\sum_w |\mathcal{E}_w| = E$, plus a `window_id` vector of shape $(E,)$ (`int64`). No message passing ever crosses window boundaries.

### 3.5 `G5`: Host-Service Heterogeneous Graph
* **Node Types:**
  1. `host`: Unique anonymised hosts in $\mathcal{I}$, count $V_H$, features $\mathbf{X}_{\text{host}} \in \mathbb{R}^{V_H \times d_N}$ (`N0`–`N3`).
  2. `service`: Unique collapsed service ports $\tilde{q}^{\text{dst}}$ (from Stage 1's `dst_service_port`, where ephemeral ports are $-1$), count $V_S$. Service node features $\mathbf{X}_{\text{svc}} \in \mathbb{R}^{V_S \times 4}$ consist of $[\ln(1 + \text{flow\_count}), \ln(1 + \text{unique\_clients}), \ln(1 + \text{unique\_servers}), \mathbb{I}(\tilde{q} = -1)]$.
* **Relation Types (`PyG HeteroData`):**
  1. `('host', 'connects_to', 'host')`: shape $(2, E)$, `edge_attr` shape $(E, d_F)$, carries targets `y_bin`, `y_multi`, `flow_id`.
  2. `('host', 'uses_service', 'service')`: unique `(src_node_id, dst_service_port)` pairs active in $\mathcal{I}$, shape $(2, E_{\text{us}})$.
  3. `('service', 'served_by', 'host')`: unique `(dst_service_port, dst_node_id)` pairs active in $\mathcal{I}$, shape $(2, E_{\text{sb}})$.

### 3.6 `G6`: Directed Attack-Chain Flow Graph
* **Nodes ($\mathcal{V}_{\text{G6}}$):** Flows ($V_{\text{G6}} = E$), node features $\mathbf{X}_{\text{G6}} = \tilde{\mathbf{X}}[\mathcal{I}, \mathbf{m}_F] \in \mathbb{R}^{E \times d_F}$.
* **Directed Stepping-Stone Edges ($\mathcal{E}_{\text{G6}}$):** A directed edge $i \to j$ exists if the destination host of flow $i$ becomes the source host of flow $j$ within chain window $\tau \in \{30\text{ s}, 120\text{ s}, 600\text{ s}\}$ (excluding self-loops where $u_i = v_i = v_j$):
  $$(i \to j) \in \mathcal{E}_{\text{G6}} \iff v_i = u_j \;\land\; u_i \ne v_j \;\land\; 0 \le t_j^{\text{start}} - t_i^{\text{start}} \le \tau$$
* **Anti-Explosion Guard:** Each flow $j$ links to at most the $k_{\max} = 20$ most recent incoming flows $i$ terminating at $u_j$ within $\tau$.
* **Tensor Shapes (`PyG Data`):**
  * `x`: $(E, d_F)$ (`float32`)
  * `edge_index`: $(2, E_{\text{G6}})$ (`int64`), where $E_{\text{G6}} \le k_{\max} E$
  * `edge_attr`: $(E_{\text{G6}}, 2)$ (`float32`) — $[\ln(1 + (t_j^{\text{start}} - t_i^{\text{start}})),\; \ln(1 + \max(0, t_j^{\text{start}} - t_i^{\text{end}}))]$
  * `y_bin`, `y_multi`, `flow_id`: $(E,)$

---

## 4. Node Feature Engineering (`N0`–`N3`) & Frozen Node Scaling

Applies to host/endpoint-node graphs (`G1`, `G2`, `G4`, `G5`). For every node $v \in \mathcal{V}$ within a graph slice $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, let $\mathcal{E}_{\text{out}}(v)$ and $\mathcal{E}_{\text{in}}(v)$ be its outgoing and incoming edges, and $\mathcal{E}(v) = \mathcal{E}_{\text{out}}(v) \cup \mathcal{E}_{\text{in}}(v)$.

| Config | Dimension | Exact Mathematical Definition |
| :--- | :--- | :--- |
| **`N0`** (Constant) | $d_{\text{N0}} = 8$ | $\mathbf{x}_v^{\text{N0}} = \mathbf{1}_{8}$ (canonical E-GraphSAGE initialisation; forces all discrimination into edge message passing) |
| **`N1`** (Structural) | $d_{\text{N1}} = 6$ | $\Big[\ln(1 + |\mathcal{E}_{\text{in}}(v)|),\; \ln(1 + |\mathcal{E}_{\text{out}}(v)|),\; \ln(1 + |\mathcal{N}_{\text{in}}(v)|),\; \ln(1 + |\mathcal{N}_{\text{out}}(v)|),\; \ln(1 + |\mathcal{P}_{\text{dst}}(v)|),\; \frac{|\mathcal{E}_{\text{out}}(v)|}{|\mathcal{E}(v)| + 10^{-6}}\Big]$ where $\mathcal{P}_{\text{dst}}(v)$ is the set of unique collapsed destination ports contacted by $v$ |
| **`N2`** (Aggregated Flow Stats) | $d_{\text{N2}} = 6 + 6|\mathcal{S}_{\text{core}}|$ | Concatenate `N1` with per-node incoming and outgoing $(\text{mean}, \text{std}, \text{signed-log-sum})$ of the core attributes $\mathcal{S}_{\text{core}}$ (using raw-imputed values before scaling; omit duration under `F6`) |
| **`N3`** (`N2` + Timing & Burstiness) | $d_{\text{N3}} = d_{\text{N2}} + 3$ | Concatenate `N2` with: (1) Activity span $\ln(1 + t_{\max}(v) - t_{\min}(v))$; (2) Mean log inter-flow time $\mu_{\Delta t}(v)$; and (3) Goh–Barabási burstiness index: $$B(v) = \frac{\sigma_{\Delta t}(v) - \mu_{\Delta t}(v)}{\sigma_{\Delta t}(v) + \mu_{\Delta t}(v) + 10^{-6}} \in [-1, 1]$$ where $\Delta t_m = t_{m+1}^{\text{start}} - t_{m}^{\text{start}}$ are the sorted inter-flow gaps for node $v$ (set $B(v) = 0$ if $|\mathcal{E}(v)| < 2$). |

**Frozen Node Scaler Rule:** For `N1`, `N2`, and `N3`, fit a RobustScaler + $[-10, +10]$ clipper **strictly on the node matrix $\mathbf{X}_{\text{node}}^{\text{tr}}$ of Period 1 Train ($\mathcal{G}_{\text{tr}}$)**. Save these parameters in `frozen_stage2_recipe.json` so validation, test, and Stages 3–7 apply the exact same transformation without leakage.

---

## 5. Standardized GNN Probe Backbones (For Controlled RQ1 Comparison)

To isolate the effect of **graph design** from architecture variance during Stage 2, every graph construction is probed using a standardised 2-layer GraphSAGE-family backbone (hidden dimension $h = 128$, dropout $p = 0.2$, ReLU activations, `mean` aggregator, neighbour fan-out `[25, 10]` for large graphs). Full architecture comparisons (`E-GAT`, `GINE`, `TGN`) occur on the frozen graph recipe in Stage 5.

### 5.1 Edge-Centric Probe (`E-GraphSAGE` for `G1`, `G2`, `G4`)
At each layer $l \in \{1, 2\}$, every node $v$ aggregates messages from all incident edges (both incoming and outgoing, with a 1-bit direction flag $r_{e} \in \{0, 1\}$ appended to $\tilde{\mathbf{x}}_e$):

$$\mathbf{h}_{\mathcal{N}(v)}^{(l)} = \frac{1}{|\mathcal{E}(v)|} \sum_{e=(u,v) \in \mathcal{E}(v)} \mathbf{W}_{\text{msg}}^{(l)} \Big[\mathbf{h}_{u}^{(l-1)} \;\big\|\; \tilde{\mathbf{x}}_e \;\big\|\; r_e\Big] \in \mathbb{R}^{h}$$

$$\mathbf{h}_{v}^{(l)} = \operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}\!\left(\mathbf{W}_{\text{upd}}^{(l)} \Big[\mathbf{h}_{v}^{(l-1)} \;\big\|\; \mathbf{h}_{\mathcal{N}(v)}^{(l)}\Big]\right)\right)\right) \in \mathbb{R}^{h}$$

where $\mathbf{h}_{v}^{(0)} = \mathbf{W}_{\text{in}} \mathbf{x}_{v} \in \mathbb{R}^{h}$. For each target flow $e_i = (u_i, v_i)$, the edge classification logits $\mathbf{z}_{e_i} \in \mathbb{R}^{C}$ are:

$$\mathbf{z}_{e_i} = \mathbf{W}_{\text{cls}, 2} \operatorname{ReLU}\!\left(\mathbf{W}_{\text{cls}, 1} \Big[\mathbf{h}_{u_i}^{(L)} \;\big\|\; \mathbf{h}_{v_i}^{(L)} \;\big\|\; \tilde{\mathbf{x}}_{e_i}\Big]\right)$$

* **Tensor Flow:** `x` $(V, d_N) \to \mathbf{H}^{(2)}$ $(V, 128)$; Edge concat $(E, 256 + d_F) \to \mathbf{Z}$ $(E, C)$.

### 5.2 Flow-Node Probe (`GraphSAGE-EdgeAttr` for `G3`, `G6`)
For flow-as-node graphs, flow $i$ starts with $\mathbf{h}_i^{(0)} = \mathbf{W}_{\text{in}} \tilde{\mathbf{x}}_i \in \mathbb{R}^{h}$, aggregates over linked flow neighbours $\mathcal{N}(i)$ using edge attributes $\mathbf{e}_{ji}$ (time delta and relation type), and classifies directly from $\mathbf{h}_i^{(L)}$ concatenated with a residual skip connection $\tilde{\mathbf{x}}_i$:

$$\mathbf{z}_i = \mathbf{W}_{\text{cls}, 2} \operatorname{ReLU}\!\left(\mathbf{W}_{\text{cls}, 1} \Big[\mathbf{h}_i^{(L)} \;\big\|\; \tilde{\mathbf{x}}_i\Big]\right) \in \mathbb{R}^{C}$$

### 5.3 Heterogeneous Probe (`HeteroSAGE` for `G5`)
Performs relation-specific `E-GraphSAGE` aggregation on `('host', 'connects_to', 'host')` and standard `SAGEConv` on `('host', 'uses_service', 'service')` and `('service', 'served_by', 'host')`, summing projected messages per target node type before applying the identical edge readout $\mathbf{z}_{e_i}$ on `connects_to` edges.

### 5.4 Training Objective (Standardised Across All Probes)
Compare Class-Weighted Cross-Entropy vs. Logit-Adjusted Cross-Entropy (using frozen Stage 1 Period-1 priors $\boldsymbol{\pi}^{(1)}$) during validation selection:

$$\mathcal{L}_{\text{LA}}(\mathbf{z}_i, y_i) = -\ln \frac{\exp\!\big(z_{i, y_i} + \tau_{\text{la}} \ln \pi_{y_i}^{(1)}\big)}{\sum_{c \in \mathcal{Y}_1} \exp\!\big(z_{i, c} + \tau_{\text{la}} \ln \pi_c^{(1)}\big)}, \quad \tau_{\text{la}} = 1.0$$

At inference time on $\mathcal{I}_{\text{te}}$, raw logits $\mathbf{z}_i$ (without the prior offset) produce balanced predictions that prevent rare attack classes from being overwhelmed by Benign traffic.

---

## 6. Formal Mathematics for the Seven Suitability Tests (`T1`–`T7`)

### `T1`: Homophily & Class-Adjusted Neighbourhood Purity
Raw homophily is misleading on imbalanced NIDS datasets (a graph with $95\%$ Benign traffic has $\sim 90\%$ raw homophily even under completely random edges). Therefore, Stage 2 computes both **Raw Neighbourhood Purity** and **Class-Adjusted Homophily** $\hat{H}$ (Lim et al., NeurIPS 2021):

* **Edge-Incidence Neighbourhood Purity (for `G1`, `G2`, `G4`, `G5`):** For each flow $e = (u, v)$, let $\mathcal{E}_{\text{adj}}(e) = (\mathcal{E}(u) \cup \mathcal{E}(v)) \setminus \{e\}$. For each class $c \in \mathcal{Y}_1$ with frequency $\pi_c = n_c / E$:
  $$h_c = \frac{\sum_{e : y_e = c} \sum_{e' \in \mathcal{E}_{\text{adj}}(e)} \mathbb{I}(y_{e'} = c)}{\sum_{e : y_e = c} |\mathcal{E}_{\text{adj}}(e)|}$$
* **Flow-Node Homophily (for `G3`, `G6`):** Same formula with $\mathcal{E}_{\text{adj}}(i) = \mathcal{N}(i)$ over flow-to-flow edges.
* **Class-Adjusted Homophily ($\hat{H} \in [0, 1]$):**
  $$\hat{H} = \frac{1}{|\mathcal{Y}_1| - 1} \sum_{c \in \mathcal{Y}_1} \max\!\left(0, \; h_c - \pi_c\right)$$
  A value $\hat{H} \approx 0$ signals that connected flows do not share attack labels better than chance; $\hat{H} \gg 0$ confirms genuine structural homophily.

### `T2`: Graph Gain Over Standard Tabular Baselines
Let $M(\cdot)$ denote Known-Class Macro-F1 (primary) and Binary AUPRC (secondary) on $\mathcal{I}_{\text{te}}$, averaged over $S = 5$ seeds. Define the best non-graph tabular baseline on feature set $F$ as $M_{\text{tab}}^{*}(F) = \max\big(M(\text{XGB}_F), M(\text{RF}_F), M(\text{MLP}_F)\big)$.

$$\Delta_{\text{T2}}(G, F, N) = M(\text{GNN}_{G, F, N}) - M_{\text{tab}}^{*}(F)$$

Compute the $95\%$ paired bootstrap confidence interval $[\text{CI}_{\text{lo}}^{\text{T2}}, \text{CI}_{\text{hi}}^{\text{T2}}]$ by resampling the $N_{\text{te}}$ test flows with replacement $B = 1000$ times, paired across models.

### `T3`: Topology-Destroyed Control (Maslov–Sneppen Degree-Preserving Rewiring)
To test whether a GNN genuinely uses *community/network topology* rather than simply benefitting from node degrees or edge self-features, construct a topology-destroyed control graph $\mathcal{G}^{\text{rew}}$ using the **Maslov–Sneppen Double-Edge Swap** algorithm:

1. Repeat for $R = 10 \cdot |\mathcal{E}|$ iterations:
   * Uniformly sample two directed edges $e_1 = (u_1, v_1)$ and $e_2 = (u_2, v_2)$ such that $u_1 \ne u_2$, $v_1 \ne v_2$, $u_1 \ne v_2$, and $u_2 \ne v_1$.
   * Rewire endpoints: $e_1' = (u_1, v_2)$ and $e_2' = (u_2, v_1)$, **keeping each edge's original feature vector $\tilde{\mathbf{x}}_{e_1}, \tilde{\mathbf{x}}_{e_2}$ and label $y_{e_1}, y_{e_2}$ attached to the flow**.
2. **Exact Invariants Preserved:** Every node retains its exact in-degree $d_{\text{in}}(v)$ and out-degree $d_{\text{out}}(v)$; every flow retains its exact features and label. Only higher-order topological structure (homophily, triangles, host-to-host communities, attack paths) is destroyed.
3. Recompute `N1`–`N3` on $\mathcal{G}^{\text{rew}}$, train the identical GNN probe over 5 seeds on $\mathcal{G}_{\text{tr}}^{\text{rew}}$, and evaluate on $\mathcal{G}_{\text{te}}^{\text{rew}}$.
4. **Survival Criterion:**
   $$\Delta_{\text{T3}}(G, F, N) = M(\text{GNN}_{\text{true}}) - M(\text{GNN}_{\text{rewired}})$$
   Passes `T3` if and only if $\text{CI}_{\text{lo}}^{\text{T3}} > 0$ (paired bootstrap $95\%$ CI clear of zero).

### `T4`: Gain Over Engineered-Neighbourhood Tabular Baseline
$$\Delta_{\text{T4}}(G, F, N) = M(\text{GNN}_{G, F, N}) - M(\text{XGB}_{\text{T4}, F})$$
Passes `T4` if and only if $\text{CI}_{\text{lo}}^{\text{T4}} > 0$. If $\Delta_{\text{T2}} > 0$ but $\Delta_{\text{T4}} \le 0$, Stage 2 cleanly diagnoses that the GNN's gain comes purely from 1-hop feature aggregation rather than learned multi-hop propagation.

### `T5`: Identity-Shortcut Safeguard & Local-ID Invariance Audit
Raw IPs are already purged in Stage 1. Stage 2 adds a mathematical verification check to guarantee zero residual host-ID leakage:
* Evaluate the trained Period-1 GNN on Period 2 twice:
  1. Using stream-consistent IDs (`src_node_id`, `dst_node_id`) $\to$ predictions $\hat{\mathbf{y}}_{\text{stream}}$.
  2. Using period-local re-salted IDs (`src_node_local_K5`, `dst_node_local_K5`) $\to$ predictions $\hat{\mathbf{y}}_{\text{local}}$.
* **Invariance Assertion:** For inductive message-passing models without learnable node-ID tables, predictions must satisfy:
  $$\Delta_{\text{T5}} = \left|M(\hat{\mathbf{y}}_{\text{stream}}) - M(\hat{\mathbf{y}}_{\text{local}})\right| < 10^{-5}$$
  Any violation flags a subtle node-index ordering or embedding bug before Stage 3 begins.

### `T6`: Temporal Structural Stability Across Periods $p \in \{1, \dots, 5\}$
Without training any models on Periods 3–5, build per-period snapshots $\mathcal{G}_1, \dots, \mathcal{G}_5$ for each graph construction and compute:
* Graph density: $\rho_p = \frac{|\mathcal{E}_p|}{|\mathcal{V}_p|(|\mathcal{V}_p| - 1)}$
* Host persistence (Jaccard overlap with Period $p-1$): $J_V(p-1, p) = \frac{|\mathcal{V}_{p-1} \cap \mathcal{V}_p|}{|\mathcal{V}_{p-1} \cup \mathcal{V}_p|}$
* Degree distribution drift (Jensen–Shannon Divergence against Period 1):
  $$\text{JSD}\big(P_{\text{deg}}^{(1)} \,\|\, P_{\text{deg}}^{(p)}\big) = \frac{1}{2} D_{\text{KL}}\!\left(P_{\text{deg}}^{(1)} \,\|\, M\right) + \frac{1}{2} D_{\text{KL}}\!\left(P_{\text{deg}}^{(p)} \,\|\, M\right), \quad M = \frac{1}{2}\big(P_{\text{deg}}^{(1)} + P_{\text{deg}}^{(p)}\big)$$
  where $P_{\text{deg}}^{(p)}$ is the log-binned node degree histogram.

### `T7`: Computational Cost Profile
Record per graph construction: graph build wall-clock time ($t_{\text{build}}$ in seconds), peak CPU RAM ($\text{RAM}_{\text{peak}}$ in MB), peak GPU VRAM ($\text{VRAM}_{\text{peak}}$ in MB), edge-to-flow expansion ratio $E_{\text{graph}} / E_{\text{flows}}$, and mean training time per epoch ($t_{\text{epoch}}$ in seconds).

---

## 7. Controlled Execution Funnel & Freeze Decision Rule

Running a naive Cartesian product ($6$ graphs $\times$ $3$ window params $\times$ $4$ node features $\times$ $3$ edge feature sets $\times$ $5$ seeds $\times$ $2$ controls) would require $> 1{,}500$ GPU runs. Instead, Stage 2 executes a **4-Phase Controlled Funnel** that tests every hypothesis cleanly in $\sim 120$–$180$ fast probe runs:

1. **Phase 2A — Tabular Ceilings & Feature-Set Screening:** Run `XGBoost`, `RF`, `MLP`, and `XGBoost-T4` across `F1`, `F2`, `F6` (5 seeds each). Records the `T2`/`T4` ceilings and measures the tabular impact of `F2` (collinearity pruning) and `F6` (removing v3 temporal features).
2. **Phase 2B — Zero-GPU Structural & Cost Audit (`T1`, `T6`, `T7`):** Build all candidate graphs (`G1`, `G2`, `G3` across $\Delta \in \{1, 5\text{ min}\}$, `G4` across $\Delta \in \{1, 5, 15\text{ min}\}$, `G5`, `G6` across $\tau \in \{30\text{ s}, 2\text{ min}, 10\text{ min}\}$). Compute `T1` ($\hat{H}$), `T6`, and `T7`. For parameterised graphs (`G3`, `G4`, `G6`), select the parameter ($\Delta^*$ or $\tau^*$) maximising class-adjusted homophily $\hat{H}$ subject to fitting within the memory budget (`VRAM < 16 GB`).
3. **Phase 2C — Node-Feature Ablation (`N0`–`N3`):** On the primary host graph `G1` with `F2`, evaluate `N0`, `N1`, `N2`, and `N3` (5 seeds each) plus `T3` rewired controls. Select the best node feature set $N^*$ (requiring $\text{CI}_{\text{lo}}$ improvement over `N0`; otherwise prefer simpler `N0`/`N1` for lower leakage and drift).
4. **Phase 2D — Full Graph & Feature-Mask Showdown (`G1`–`G6` + `T3` + `T5`):**
   * Evaluate all 6 constructions (`G1`, `G2`, `G3`($\Delta^*$), `G4`($\Delta^*$), `G5`, `G6`($\tau^*$)) with $N^*$ on `F1`, `F2`, and `F6` (5 seeds each).
   * Run the `T3` Maslov–Sneppen rewired control (5 seeds) and `T5` local-ID invariance audit on the top-3 constructions (and any construction beating `T2`).

### Formal Freeze Decision Rule
Evaluate every tested candidate $(G, F, N)$ on `Known-Class Macro-F1` on $\mathcal{I}_{\text{te}}$:

* **Verdict `SUITABLE_CONFIRMED`:** At least one candidate satisfies **all three**:
  1. $\text{CI}_{\text{lo}}^{\text{T4}} > 0$ (beats `XGBoost` + engineered rolling host aggregates)
  2. $\text{CI}_{\text{lo}}^{\text{T3}} > 0$ (survives degree-preserving topology destruction)
  3. $\Delta_{\text{T5}} < 10^{-5}$ (passes local-ID invariance)
  *Action:* Freeze the highest Macro-F1 passing candidate (tie-break: lower `T7` build+epoch cost, then higher rare-class recall) into `frozen_stage2_recipe.json`.
* **Verdict `AGGREGATION_ONLY`:** A candidate beats `T2` ($\text{CI}_{\text{lo}}^{\text{T2}} > 0$) and survives `T3` or `N2`/`N3`, but fails to beat `T4` ($\text{CI}_{\text{lo}}^{\text{T4}} \le 0$).
  *Action:* Record this explicitly as an RQ1 finding (*GNN value equals 1-hop host aggregation, not learned multi-hop propagation*). Freeze the best valid graph passing `T5` and `T7` to proceed with Stages 3–7 under this documented caveat.
* **Verdict `NEGATIVE_SUITABILITY`:** No candidate beats `T2` ($\text{CI}_{\text{lo}}^{\text{T2}} \le 0$) or all gains vanish under `T3`.
  *Action:* Report as a rigorous negative RQ1 finding on NetFlow v3; freeze the highest-performing valid graph (defaulting to `G1` if tied) so Stages 3–7 still characterise continual updating and explanation drift on GNN-NIDS.

---

## 8. End-to-End Pseudocode (Stage 2)

```text
ALGORITHM Stage2_GraphSuitability(dataset_id, seeds=[42, 43, 44, 45, 46]):

    // ---------------------------------------------------------
    // 2.0 Load Immutable Stage 1 Artifacts (K=5 Cadence)
    // ---------------------------------------------------------
    topo, labels, X_raw, X_scaled, prep <- LoadStage1Artifacts(dataset_id, K=5)
    idx_tr  <- Where(labels.period_K5 == 1 AND labels.split_K5 == 0)
    idx_val <- Where(labels.period_K5 == 1 AND labels.split_K5 == 1)
    idx_te  <- Where(labels.period_K5 == 2)

    Y1_classes <- Unique(labels.y_multi[idx_tr])          // Known classes in Period 1
    eval_mask_multi <- IsIn(labels.y_multi[idx_te], Y1_classes)

    // ---------------------------------------------------------
    // 2.1 Phase 2A: Causal T4 Aggregates & Tabular Ceilings
    // ---------------------------------------------------------
    A_t4_full   <- ComputeCausalRollingHostAggregates(topo, X_raw, windows=[60, 300, 900],
                                                      include_duration=True)
    A_t4_notemp <- ComputeCausalRollingHostAggregates(topo, X_raw, windows=[60, 300, 900],
                                                      include_duration=False)
    SaveNumpy(dataset_id, "t4_aggregates_K5.npy", A_t4_full)

    tabular_results <- {}
    FOR F IN ["F1", "F2", "F6"]:
        mask <- prep.masks[F]
        A_t4 <- A_t4_notemp IF F == "F6" ELSE A_t4_full
        X_t4 <- Concat([X_raw[:, mask], A_t4], axis=1)

        tabular_results[F]["XGB"]    <- TrainEvalTabular("XGB", X_raw[:, mask], idx_tr, idx_val, idx_te, Y1_classes, seeds)
        tabular_results[F]["RF"]     <- TrainEvalTabular("RF",  X_raw[:, mask], idx_tr, idx_val, idx_te, Y1_classes, seeds)
        tabular_results[F]["MLP"]    <- TrainEvalTabular("MLP", X_scaled[:, mask], idx_tr, idx_val, idx_te, Y1_classes, seeds)
        tabular_results[F]["XGB_T4"] <- TrainEvalTabular("XGB", X_t4, idx_tr, idx_val, idx_te, Y1_classes, seeds)
        AppendTestEvalLog(dataset_id, "Phase2A", F, tabular_results[F])

    // ---------------------------------------------------------
    // 2.2 Phase 2B: Zero-GPU Structural & Cost Audit (T1, T6, T7)
    // ---------------------------------------------------------
    struct_audit <- {}
    FOR (G_id, params) IN EnumerateGraphCandidates(G1..G6):
        // T1 & T7 on Period 1 Train + Period 2 Test
        t0 <- Clock()
        G_tr <- BuildGraph(topo[idx_tr], X_scaled[idx_tr], prep.masks["F2"], G_id, params, node_cfg="N0")
        build_sec <- Clock() - t0

        H_raw, H_adj <- ComputeHomophilyAndAdjustedPurity(G_tr, labels.y_multi[idx_tr], Y1_classes)
        T6_stats     <- ComputePerPeriodTemporalStability(topo, labels, G_id, params, K=5)
        struct_audit[(G_id, params)] <- {H_raw, H_adj, build_sec, mem_mb, T6_stats}

    // Freeze optimal window/chain params (Delta*, tau*) for G3, G4, G6 by T1 & T7
    selected_params <- SelectBestParamsPerGraph(struct_audit, max_vram_gb=16)

    // ---------------------------------------------------------
    // 2.3 Phase 2C: Node-Feature Ablation (N0..N3) on G1
    // ---------------------------------------------------------
    node_ablation <- {}
    FOR N_cfg IN ["N0", "N1", "N2", "N3"]:
        G_tr, node_scaler <- BuildGraphAndFitNodeScaler(topo[idx_tr], X_raw[idx_tr], X_scaled[idx_tr],
                                                        prep.masks["F2"], "G1", {}, N_cfg)
        G_val <- BuildGraphWithFrozenScaler(topo[idx_tr U idx_val], ..., node_scaler)
        G_te  <- BuildGraphWithFrozenScaler(topo[idx_te], ..., node_scaler)

        preds_te <- TrainEvalGNNProbe("E-GraphSAGE", G_tr, G_val, G_te, idx_val, Y1_classes, seeds)
        node_ablation[N_cfg] <- EvaluateMetrics(preds_te, labels[idx_te], eval_mask_multi)

    N_star <- SelectBestNodeFeatureConfig(node_ablation, prefer_simpler_if_tied=True)

    // ---------------------------------------------------------
    // 2.4 Phase 2D: Full Showdown (G1..G6 x F1/F2/F6) + T3 + T5
    // ---------------------------------------------------------
    gnn_results <- {}
    FOR G_id IN ["G1", "G2", "G3", "G4", "G5", "G6"]:
        params <- selected_params[G_id]
        probe  <- MapGraphToProbeArchitecture(G_id)   // E-GraphSAGE | GraphSAGE | HeteroSAGE
        FOR F IN ["F1", "F2", "F6"]:
            G_tr, node_scaler <- BuildGraphAndFitNodeScaler(topo[idx_tr], X_raw[idx_tr], X_scaled[idx_tr],
                                                            prep.masks[F], G_id, params, N_star)
            G_val <- BuildGraphWithFrozenScaler(topo[idx_tr U idx_val], ..., node_scaler)
            G_te  <- BuildGraphWithFrozenScaler(topo[idx_te], ..., node_scaler)

            preds_te, cost <- TrainEvalGNNProbe(probe, G_tr, G_val, G_te, idx_val, Y1_classes, seeds)

            // Paired Bootstrap vs T2 and T4
            ci_T2 <- PairedBootstrapCI(preds_te, BestTabularPreds(tabular_results[F]), B=1000)
            ci_T4 <- PairedBootstrapCI(preds_te, tabular_results[F]["XGB_T4"].preds, B=1000)
            gnn_results[(G_id, F)] <- {metrics, preds_te, ci_T2, ci_T4, cost, node_scaler}
            AppendTestEvalLog(dataset_id, "Phase2D", (G_id, F), metrics)

    // Run T3 (Maslov-Sneppen Rewired Control) & T5 (Local-ID Invariance) on Top-3 Candidates
    top_candidates <- RankCandidatesByMacroF1(gnn_results, top_k=3)
    FOR (G_id, F) IN top_candidates:
        G_tr_rew  <- MaslovSneppenRewire(G_tr, swaps = 10 * NumEdges(G_tr), seed=42)
        G_val_rew <- MaslovSneppenRewire(G_val, swaps = 10 * NumEdges(G_val), seed=42)
        G_te_rew  <- MaslovSneppenRewire(G_te,  swaps = 10 * NumEdges(G_te),  seed=42)

        preds_rew <- TrainEvalGNNProbe(probe, G_tr_rew, G_val_rew, G_te_rew, idx_val, Y1_classes, seeds)
        ci_T3     <- PairedBootstrapCI(gnn_results[(G_id, F)].preds_te, preds_rew, B=1000)

        // T5: Re-evaluate trained checkpoint using Period-Local Host IDs
        G_te_local  <- BuildGraphWithLocalIDs(topo[idx_te], ..., node_scaler)
        preds_local <- PredictWithTrainedProbe(checkpoints[(G_id, F)], G_te_local)
        delta_T5    <- Abs(MacroF1(preds_te) - MacroF1(preds_local))

        gnn_results[(G_id, F)].update({ci_T3, delta_T5})

    // ---------------------------------------------------------
    // 2.5 Apply Freeze Rule, Save Reusable Artifacts & Exit Gate
    // ---------------------------------------------------------
    recipe <- ApplyStage2FreezeDecisionRule(gnn_results, tabular_results, struct_audit)
    SaveJSON(dataset_id, "frozen_stage2_recipe.json", recipe)
    SaveJSON(dataset_id, "suitability_results.json", {tabular_results, struct_audit, node_ablation, gnn_results})
    RunStage2ExitGateAssertions(dataset_id)
    RETURN recipe
```

---

## 9. Output Artifact Contract (Interface to Stages 3–7)

Every dataset writes an immutable directory under `artifacts/stage2/{dataset_id}/`. **Stages 3–7 never re-run graph suitability sweeps**; they load `frozen_stage2_recipe.json` and call the canonical `build_graph()` factory defined below.

```text
artifacts/stage2/{dataset_id}/
├── frozen_stage2_recipe.json     # Canonical winning (G*, params*, F*, N*, loss*, verdict, node_scaler)
├── suitability_results.json      # Full T1-T7 tables, bootstrap CIs, Wilcoxon p-values, effect sizes
├── tabular_baselines.parquet     # Per-seed & per-class metrics for XGBoost, RF, MLP, XGBoost-T4
├── t4_aggregates_K5.npy          # Shape (N, 78), float32 — cached causal rolling aggregates for reuse
├── probe_predictions_P2.npz      # Period-2 test logits for top candidates (for reproducible CI recomputation)
└── test_eval_log.jsonl           # Append-only audit log of every Period-2 test evaluation
```

### 9.1 Canonical `frozen_stage2_recipe.json` Schema
```json
{
  "dataset_id": "unsw_v3",
  "suitability_verdict": "SUITABLE_CONFIRMED | AGGREGATION_ONLY | NEGATIVE_SUITABILITY",
  "graph_id": "G1",
  "graph_params": {"delta_sec": null, "tau_sec": null, "k_max": 20},
  "feature_mask_id": "F2",
  "node_feature_id": "N1",
  "loss_type": "logit_adjusted",
  "prediction_unit": "edge | flow_node",
  "frozen_node_scaler": {"q50": [...], "scale": [...], "clip": [-10.0, 10.0]},
  "best_t4_macro_f1": 0.0,
  "winning_gnn_macro_f1": 0.0,
  "ci_t3": [0.0, 0.0],
  "ci_t4": [0.0, 0.0],
  "delta_t5": 0.0
}
```

### 9.2 Reusable Graph Builder Interface (Shared Library Contract)
To prevent silent divergence between Stage 2 and Stages 3–7, all graph construction code must expose one pure, stateless function:

```text
build_graph(
    topo_slice: DataFrame,          // Row-subset of Stage 1 topology.parquet
    X_raw_slice: ndarray,           // Shape (E, d_F1) — for N2/N3 node aggregation
    X_scaled_slice: ndarray,        // Shape (E, d_F1) — frozen Period-1 scaled features
    feature_mask: ndarray[bool],    // Shape (d_F1,)   — from Stage 1 preprocessor
    recipe: dict,                   // frozen_stage2_recipe.json (or explicit override)
    use_local_ids: bool = False     // True for U1 reset policy & T5 check
) -> PyG Data | HeteroData
```

**Guaranteed Output Invariant:** The returned graph object **always** stores `data.flow_id` of shape $(E,)$ (`int64`), strictly aligned with the input rows of `topo_slice`.

---

## 10. Automated Exit Gate (Verification Checklist Before Stage 3)

Stage 2 is marked **COMPLETE** only when all 8 automated assertions pass:

1. **Zero Future Leakage in `T4`:** Unit-test `ComputeCausalRollingHostAggregates` by mutating flow features at index $i + 1$ and asserting `A_t4[i]` is bit-for-bit unchanged.
2. **Exact Degree Preservation in `T3`:** Assert that for every node $v$, `in_degree(G_rew)[v] == in_degree(G)[v]` and `out_degree(G_rew)[v] == out_degree(G)[v]`, and that edge-feature multiset and label counts are identical while at least $80\%$ of edges changed endpoints.
3. **`T5` Identity-Shortcut Invariance:** Assert `delta_t5 < 1e-5` on the frozen winning graph construction.
4. **Quarantined Periods Untouched:** Assert `test_eval_log.jsonl` contains **zero** evaluations on `period_K5` $\in \{3, 4, 5\}$.
5. **Alignment Integrity:** Assert `np.array_equal(G_te.flow_id.numpy(), topo.loc[idx_te, "flow_id"].to_numpy())` for all edge-centric and flow-node graph builders.
6. **Valid Node Scaler Freeze:** Assert `frozen_node_scaler` has finite `q50` and strictly positive `scale` ($\ge 10^{-6}$), and produces zero `NaN`/`Inf` on Periods 1 through 5.
7. **Deterministic Reproducibility:** Re-run `build_graph()` twice with the same slice and recipe; assert byte-level equality of `edge_index`, `x`, and `edge_attr`.
8. **Recipe Completeness:** Assert `frozen_stage2_recipe.json` validates against the Section 9.1 schema and explicitly logs one of the three valid verdicts (`SUITABLE_CONFIRMED`, `AGGREGATION_ONLY`, or `NEGATIVE_SUITABILITY`).
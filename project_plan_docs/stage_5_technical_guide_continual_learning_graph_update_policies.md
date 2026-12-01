# Stage 5 Technical Guide: Continual Learning & Graph-Update Policies (RQ3)

**Project:** Updating Graph-Based Intrusion Detectors Under Drift on NetFlow v3

**Document:** Stage 5 of 7 | **Status:** Pre-Implementation Specification (v1.0)

**Inputs:** Immutable Stage 1–4 artifacts (`artifacts/stage1..stage4/{dataset_id}/`) and shared libraries (`build_graph`, `build_task_targets`, `build_task_head`, `GraphPolicyEngine`, `select_budgeted_indices`)

**Outputs:** Ranked continual-learning and graph-update policy (`U1`–`U5`) benchmarks across scenarios `S1`–`S3`, **Attack Stability vs. Benign Plasticity** metrics, compute–memory–accuracy Pareto frontiers, reusable `ContinualTrainer` & `ReplayBufferManager` engines, `C1` trigger audit, and **Tier-1 Checkpoint Trajectories** consumed by Stages 6 and 7.

---

## 1. Stage 5 Objectives, Consumed Contract & Scope Boundaries

Stage 5 directly answers **RQ3**: *Which continual-learning strategies and graph-update policies best balance **attack stability** (minimising forgetting of old and rare attacks) and **benign plasticity** (adapting to evolving normal traffic to suppress false-positive spikes) under realistic memory, label-budget, label-delay, and compute limits?*

> **Scope Note on Custom Algorithms:** Custom algorithms (`C1`–`C4`) are **not** built in Stage 5 (they are gated and constructed in Stage 7 once both Stage 5 forgetting and Stage 6 explanation-drift diagnostics are complete). However, Stage 5 specifies and exports the reusable **Replay Buffer Manager** (Section 4.1) and **Continual Trainer Engine** (Section 7) upfront so Stage 7 can plug in `C1`–`C4` with zero pipeline duplication, and Stage 5 outputs the formal empirical audit for the **`C1` (Topology-Aware Replay) trigger**.

### 1.1 Literature-Backed Scope Boundaries
* **Excluded (per Study Plan Section 3.2):** Synaptic Intelligence (`SI`) and Learning without Forgetting (`LwF`) are omitted from the Class-Incremental (`S2`) sweep, as prior continual-learning benchmarks (van de Ven & Tolias, 2019; Masana et al., 2022) already establish that pure weight regularisation collapses without replay in class-incremental regimes.
* **Retained Regularisation Benchmarks:** `EWC` (standard parameter-importance reference) and `TWP` (graph topology-aware weight preservation) serve as the controlled regularisation baselines.

### 1.2 Consumed Artifacts (Read-Only from Stages 1–4)

| Source | Artifact | Shape / Type | Stage 5 Usage |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `topology.parquet`, `labels_and_periods.parquet` | $(N, 10)$, $(N, 7)$ | Flow topology, anonymised stream/local IDs, ground-truth targets, $K \in \{5, 10\}$ period/split indices |
| **Stage 1** | `X_scaled_K*.npy`, `X_raw_imputed_K*.npy`, `preprocessor_K*.json` | $(N, d_{\text{F1}})$, JSON | Frozen-scaled flow features, unscaled node-aggregation features, feature masks (`m_F1`, `m_F2`, `m_F6`) |
| **Stage 2** | `frozen_stage2_recipe.json`, `build_graph()` | JSON / Function | Frozen graph $G^*$, parameters, feature mask $F^*$, node config $N^*$, `prediction_unit` |
| **Stage 3** | `frozen_stage3_task.json`, `build_task_targets()`, `build_task_head()` | JSON / Functions | Frozen `primary_task`, hop depth $L^*$, expandable multi-class classification head |
| **Stage 4** | `protocol_config.json`, `scenario_streams_K*.npz`, `label_budget_masks_K*.npz` | JSON / NPZ | Chronological streams `S1`–`S3`, schedules $\mathcal{Y}_S^{(p)}$, pre-computed Random/Oracle budget masks, $K=10$ node scaler |
| **Stage 4** | `frozen_stage4_hyperparams.json`, `GraphPolicyEngine`, `select_budgeted_indices()` | JSON / Modules | Frozen Period-1 GNN hyper-parameters (`E-GraphSAGE`, `E-GAT`, `GINE`, optional `HeteroSAGE`/`TGN`), canonical `U1`–`U5` state engine, active budget selector |

---

## 2. Expandable-Head, Dynamic-Prior & Importance-Padding Mechanics (`S2`)

In Scenario `S2` (Emerging Attacks), the cumulative active class set grows from $\mathcal{Y}^{(p-1)}$ of size $C_{p-1}$ to $\mathcal{Y}^{(p)} = \mathcal{Y}^{(p-1)} \cup \Delta \mathcal{Y}^{(p)}$ of size $C_p = C_{p-1} + \Delta C_p$ whenever new attack classes arrive in period $p$. Stage 5 enforces four exact mathematical invariants so head expansion introduces zero silent bugs across continual methods:

### 2.1 Logit-Preserving Output Head Expansion
Let the final linear layer of Stage 3's `build_task_head(..., expandable_head=True)` have weight $\mathbf{W}_{\text{cls}}^{(p-1)} \in \mathbb{R}^{C_{p-1} \times d_{\text{head}}}$ and bias $\mathbf{b}_{\text{cls}}^{(p-1)} \in \mathbb{R}^{C_{p-1}}$. Upon observing $\Delta C_p > 0$ new classes in period $p$'s labelled training set $\mathcal{L}_p(b)$:

$$\mathbf{W}_{\text{cls}}^{(p, \text{init})} = \begin{bmatrix} \mathbf{W}_{\text{cls}}^{(p-1)} \\ \mathbf{W}_{\text{new}} \end{bmatrix} \in \mathbb{R}^{C_p \times d_{\text{head}}}, \qquad \mathbf{b}_{\text{cls}}^{(p, \text{init})} = \begin{bmatrix} \mathbf{b}_{\text{cls}}^{(p-1)} \\ \mathbf{b}_{\text{new}} \end{bmatrix} \in \mathbb{R}^{C_p}$$

where $\mathbf{W}_{\text{new}} \sim \mathcal{U}\!\left(-\frac{1}{\sqrt{d_{\text{head}}}}, \frac{1}{\sqrt{d_{\text{head}}}}\right)$ and $\mathbf{b}_{\text{new}} = \mathbf{0}_{\Delta C_p}$. All shared GNN encoder parameters $\boldsymbol{\theta}_{\text{enc}}$ and all old class rows $0 \dots C_{p-1}-1$ are preserved bit-for-bit before gradient steps begin.

*(Anti-Leakage Rule: In `S2`, head expansion occurs **after** Step 1 Test evaluation of unseen period $p$ and **only** for classes actually present in the arrived labelled training subset $\mathcal{L}_p(b)$. Under label delay $d = 1$ or tight $5\%$ budgets, an emerging class is never added to the head before at least one labelled training example arrives.)*

### 2.2 Importance-Tensor Zero-Padding (for `EWC` and `TWP`)
For parameter-regularisation methods storing per-parameter importance $\Omega_k^{(p-1)}$ and reference weights $\theta_k^{*(p-1)}$, expanding $\mathbf{W}_{\text{cls}}$ and $\mathbf{b}_{\text{cls}}$ pads the importance tensor with **zeros** for the newly added $\Delta C_p$ rows:

$$\Omega_{\text{cls}}^{(p-1)} \leftarrow \begin{bmatrix} \Omega_{\text{cls}}^{(p-1)} \\ \mathbf{0}_{\Delta C_p \times d_{\text{head}}} \end{bmatrix}$$

This protects previously learned attack decision boundaries while allowing newly added class weights to adapt without artificial regularisation drag.

### 2.3 Dynamic Loss Balancing Over Active Classes
At update period $p$, let $\mathcal{D}_p^{\text{upd}} = \mathcal{L}_p(b) \cup \mathcal{B}_{p-1}$ be the combined training pool (current labelled budget + replay exemplars) with empirical class counts $n_c^{\text{upd}}$ for $c \in \mathcal{Y}^{(p)}$. Using Stage 2/4's frozen `loss_type`:
* **Logit-Adjusted CE (Preferred):** Update empirical prior $\pi_c^{\text{upd}} = \frac{\max(n_c^{\text{upd}}, 1)}{\sum_{c' \in \mathcal{Y}^{(p)}} \max(n_{c'}^{\text{upd}}, 1)}$ and optimise:
  $$\mathcal{L}_{\text{base}}(\mathbf{z}_i, y_i) = -\ln \frac{\exp\!\left(z_{i, y_i} + \tau_{\text{la}} \ln \pi_{y_i}^{\text{upd}}\right)}{\sum_{c \in \mathcal{Y}^{(p)}} \exp\!\left(z_{i, c} + \tau_{\text{la}} \ln \pi_c^{\text{upd}}\right)}, \quad \tau_{\text{la}} = 1.0$$
* **Class-Weighted CE:** $\mathcal{L}_{\text{base}}(\mathbf{z}_i, y_i) = -w_{y_i}^{\text{upd}} \ln \operatorname{softmax}(\mathbf{z}_i)_{y_i}$ with clipped inverse-frequency weights $w_c^{\text{upd}} = \operatorname{clip}\!\left(\frac{|\mathcal{D}_p^{\text{upd}}|}{|\mathcal{Y}^{(p)}| \cdot \max(n_c^{\text{upd}}, 1)},\; 0.1,\; 50.0\right)$.

---

## 3. Mathematical Specifications & Data Shapes of All 11 Continual Methods

Let $\boldsymbol{\theta} = \{\boldsymbol{\theta}_{\text{enc}}, \boldsymbol{\theta}_{\text{cls}}\}$ be the GNN parameters, $\mathcal{G}_p^{U}$ the active period-$p$ graph constructed by Stage 4's `GraphPolicyEngine` under policy $U \in \{\text{U1}, \dots, \text{U5}\}$, and $\mathcal{L}_p(b)$ the labelled training indices arriving at period $p$.

### 3.1 Family A: Reference Bounds (4 Methods)

| ID | Method | Update Rule at Period $p \ge 2$ | Operational Role |
| :--- | :--- | :--- | :--- |
| **`M01`** | **Frozen** | $\boldsymbol{\theta}_p = \boldsymbol{\theta}_1$ (no gradient updates; graph still evolves per policy $U$) | Lower bound for plasticity; tests whether updates help or harm under delay/noise |
| **`M02`** | **Naive Fine-Tuning** | Minimise $\frac{1}{|\mathcal{L}_p(b)|} \sum_{i \in \mathcal{L}_p(b)} \mathcal{L}_{\text{base}}\!\left(f_{\boldsymbol{\theta}}(\mathcal{G}_p^{U})_i, y_i\right)$ starting from $\boldsymbol{\theta}_{p-1}$ for $E_{\text{upd}} \in \{1, 3, 5\}$ epochs with $\eta_{\text{upd}} \in \{10^{-3}, 10^{-4}\}$ | Continual forgetting lower bound |
| **`M03`** | **Sliding-Window Retrain** | Re-initialise $\boldsymbol{\theta}$ from scratch and train to convergence on $\bigcup_{q = \max(1, p - W + 1)}^{p} \mathcal{L}_q(b)$ for window $W \in \{1, 3\}$ periods | Stateless retrain baseline |
| **`M04`** | **Joint Offline Retrain** | Re-initialise $\boldsymbol{\theta}$ from scratch and train to convergence on **all cumulative labelled history** $\bigcup_{q=1}^{p} \mathcal{L}_q(b)$ over cumulative graph $\mathcal{G}_p^{\text{U2}}$ | Continual accuracy upper bound **AND** mandatory offline reference model for Stage 6's CLEX drift protocol |

### 3.2 Family B: Weight Regularisation (2 Methods)

#### `M05`: Elastic Weight Consolidation (`EWC`)
After completing period $p - 1$, compute the empirical diagonal Fisher Information Matrix on the converged model $\boldsymbol{\theta}_{p-1}^{*}$ over $\mathcal{L}_{p-1}(b)$:

$$F_k^{(p-1)} = \frac{1}{|\mathcal{L}_{p-1}(b)|} \sum_{i \in \mathcal{L}_{p-1}(b)} \left(\frac{\partial \mathcal{L}_{\text{base}}\!\left(f_{\boldsymbol{\theta}_{p-1}^{*}}(\mathcal{G}_{p-1}^{U})_i, y_i\right)}{\partial \theta_k}\right)^2$$

Maintain an Online-EWC running importance matrix (decay $\gamma_{\text{ewc}} = 0.9$, preventing unbounded scale growth across $K = 10$ periods):

$$\tilde{F}_k^{(p-1)} = \gamma_{\text{ewc}} \tilde{F}_k^{(p-2)} + F_k^{(p-1)}$$

At period $p$, minimise ($\lambda \in \{10, 100, 10^3, 10^4\}$):

$$\mathcal{L}_{\text{EWC}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{task}}(\boldsymbol{\theta}; \mathcal{L}_p(b), \mathcal{G}_p^{U}) + \frac{\lambda}{2} \sum_{k} \tilde{F}_k^{(p-1)} \left(\theta_k - \theta_k^{*(p-1)}\right)^2$$

#### `M06`: Topology-Aware Weight Preservation (`TWP`, Liu et al., AAAI 2021)
`TWP` extends `EWC` to GNNs by preserving parameters that are critical not only to the classification loss but also to **local topological aggregation** (message-passing structure). For each GNN layer $l \in \{1, \dots, L^*\}$, let $\mathbf{e}_{uv}^{(l)} \in \mathbb{R}^{h}$ be the edge/neighbour attention or message norm emitted across incident edges of labelled anchors in $\mathcal{L}_{p-1}(b)$, defining the scalar topological aggregation energy:

$$E_{\text{topo}}(\boldsymbol{\theta}; \mathcal{G}_{p-1}^{U}) = \frac{1}{|\mathcal{L}_{p-1}(b)|} \sum_{i \in \mathcal{L}_{p-1}(b)} \sum_{l=1}^{L^*} \left\|\mathbf{h}_{\mathcal{N}(i)}^{(l)}(\boldsymbol{\theta})\right\|_2^2$$

Compute the topological parameter sensitivity $I_k^{\text{topo}, (p-1)} = \left(\frac{\partial E_{\text{topo}}}{\partial \theta_k}\right)^2$ and combine it with the diagonal loss Fisher $F_k^{(p-1)}$ (normalised by mean magnitude so both terms share equal scale):

$$\Omega_k^{\text{TWP}, (p-1)} = \gamma_{\text{ewc}} \Omega_k^{\text{TWP}, (p-2)} + \frac{F_k^{(p-1)}}{\bar{F}^{(p-1)} + 10^{-12}} + \beta_{\text{topo}} \frac{I_k^{\text{topo}, (p-1)}}{\bar{I}^{\text{topo}, (p-1)} + 10^{-12}}$$

with $\beta_{\text{topo}} = 0.5$ and total regularisation strength $\lambda \in \{10, 100, 10^3, 10^4\}$:

$$\mathcal{L}_{\text{TWP}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{task}}(\boldsymbol{\theta}; \mathcal{L}_p(b), \mathcal{G}_p^{U}) + \frac{\lambda}{2} \sum_{k} \Omega_k^{\text{TWP}, (p-1)} \left(\theta_k - \theta_k^{*(p-1)}\right)^2$$

### 3.3 Family C: Experience Replay (4 Methods)

All replay methods store a bounded memory buffer $\mathcal{B}_{p-1}$ of size $|\mathcal{B}_{p-1}| \le B \in \{1\text{k}, 5\text{k}, 20\text{k}\}$ flows. At each mini-batch step during period $p$, sample $m_{\text{cur}}$ flows from $\mathcal{L}_p(b)$ and $m_{\text{rep}} = \lfloor r \cdot m_{\text{cur}} \rfloor$ flows from $\mathcal{B}_{p-1}$ with replay ratio $r \in \{0.25, 0.5, 1.0\}$.

* **Graph Context Rule for Flow-Level Replay (`U1`–`U4`):** When a historical replay flow $e \in \mathcal{B}_{p-1}$ is no longer present in $\mathcal{G}_p^{U}$, it is evaluated either with its stored self-edge features (isolated 0-hop fallback under `U1`/`U3`/`U4`) or inside $\mathcal{G}_p^{\text{U2}}$ (under `U2`). When paired with policy **`U5`**, $e$ is replayed together with its stored $L^*$-hop context subgraph $\mathcal{E}_{\text{sub}}(e)$ (strictly counted toward total budget $B$).

| ID | Method | Buffer Selection / Insertion Rule | Update Objective |
| :--- | :--- | :--- | :--- |
| **`M07`** | **Random Reservoir Replay** | Vitter's Algorithm R: for the $n$-th seen labelled flow, insert with probability $\min(1, B / n)$, replacing a uniform random slot | $\mathcal{L}_{\text{task}}(\mathcal{L}_p) + \mathcal{L}_{\text{task}}(\mathcal{B}_{p-1})$ |
| **`M08`** | **Class-Balanced Replay** | Allocate equal per-class quota $q_c = \lfloor B / |\mathcal{Y}^{(p)}| \rfloor$ across all seen classes (redistributing unused quota from rare classes with $n_c < q_c$ equally across remaining classes); run reservoir sampling within each class | $\mathcal{L}_{\text{task}}(\mathcal{L}_p) + \mathcal{L}_{\text{task}}(\mathcal{B}_{p-1})$ |
| **`M09`** | **Herding / $k$-Center Replay** | For each class $c$, extract L2-normalised penultimate flow embeddings $\hat{\mathbf{u}}_i \in \mathbb{R}^{h}$ on $\mathcal{L}_p(b)$ and compute class mean $\boldsymbol{\mu}_c = \frac{1}{n_c} \sum_{i \in c} \hat{\mathbf{u}}_i$. Iteratively select exemplars $e_1, \dots, e_{q_c}$ minimising running-mean distance: $$e_t = \arg\min_{i \in \mathcal{C}_c \setminus \{e_1, \dots, e_{t-1}\}} \left\|\boldsymbol{\mu}_c - \frac{1}{t}\!\left(\hat{\mathbf{u}}_i + \sum_{j=1}^{t-1} \hat{\mathbf{u}}_{e_j}\right)\right\|_2$$ | $\mathcal{L}_{\text{task}}(\mathcal{L}_p) + \mathcal{L}_{\text{task}}(\mathcal{B}_{p-1})$ |
| **`M10`** | **DER++** (Buzzega et al., NeurIPS 2020) | Class-balanced reservoir storing triples $\big(i,\; y_i,\; \mathbf{z}_i^{\text{old}} \in \mathbb{R}^{C_{q_i}}\big)$ where $\mathbf{z}_i^{\text{old}}$ are the model's logits at insertion period $q_i$ | $$\mathcal{L}_{\text{DER++}} = \mathcal{L}_{\text{task}}(\mathcal{L}_p) + \frac{\alpha}{|\mathcal{B}_{\text{mb}}|} \sum_{j \in \mathcal{B}_{\text{mb}}} \left\|f_{\boldsymbol{\theta}}(\mathcal{G}_p^{U})_{j, :C_{q_j}} - \mathbf{z}_j^{\text{old}}\right\|_2^2 + \beta \, \mathcal{L}_{\text{task}}(\mathcal{B}_{\text{mb}})$$ with $\alpha, \beta \in \{0.1, 0.5, 1.0\}$ (note exact slice $:C_{q_j}$ for `S2` head expansion!) |

### 3.4 Family D: Graph-Specific Experience Replay (1 Method)

#### `M11`: Experience Replay GNN (`ER-GNN`, Zhou & Cao, AAAI 2021)
`ER-GNN` selects structurally and representationally informative replay exemplars per class $c$ (up to quota $q_c$) using one of three graph-aware criteria (selected on Period $1 \to 2$ validation):
1. **Mean of Features (`MF`):** Ranks candidates $i \in \mathcal{L}_{p, c}$ by minimum L2 distance to the class embedding centroid $\left\|\mathbf{u}_i - \boldsymbol{\mu}_c\right\|_2$.
2. **Coverage Maximisation (`CM`):** Greedily selects candidates $i \in \mathcal{L}_{p, c}$ that maximise the count of same-class neighbours within embedding radius $\epsilon_c$ (the 25th percentile of intra-class pairwise distances) minus already-covered candidates.
3. **Parameter Influence (`PI`):** Approximates the loss sensitivity of removing flow $i$ via the squared gradient norm on the classification head: $s_{\text{PI}}(i) = \left\|\nabla_{\boldsymbol{\theta}_{\text{cls}}} \mathcal{L}_{\text{base}}(\mathbf{z}_i, y_i)\right\|_2^2$, retaining the top-$q_c$ highest-influence flows.

When paired with policy **`U5`**, `ER-GNN` stores each selected exemplar together with its $L^*$-hop subgraph neighbourhood under the strict equalised $B$-flow memory cap, directly contrasting graph-neighbourhood replay against isolated flow replay (`M07`–`M10` under `U1`/`U3`).

### 3.5 Exact Tensor Shapes Flowing Through One Continual Update Step
For a mini-batch of $m_{\text{cur}}$ labelled current flows and $m_{\text{rep}}$ replay flows (using Stage 4's frozen neighbour fan-out `[25, 10]` when sampling subgraphs):

| Tensor | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `batch.x` | $(V_{\text{mb}}, d_{N^*})$ | `float32` | Frozen-scaled node features of sampled $L^*$-hop neighbourhood |
| `batch.edge_index` | $(2, E_{\text{mb}})$ | `int64` | Message-passing edges within sampled $L^*$-hop neighbourhood |
| `batch.edge_attr` | $(E_{\text{mb}}, d_{F^*})$ | `float32` | Frozen-scaled NetFlow v3 edge features |
| `batch.target_flow_ids` | $(m_{\text{cur}} + m_{\text{rep}},)$ | `int64` | Stage 1 canonical `flow_id` alignment keys |
| `batch.is_replay` | $(m_{\text{cur}} + m_{\text{rep}},)$ | `bool` | Distinguishes current targets (`False`) from replay targets (`True`) |
| `logits` | $(m_{\text{cur}} + m_{\text{rep}}, C_p)$ | `float32` | Active-head logits (size $C_p = |\mathcal{Y}^{(p)}|$) |
| `old_logits_buf` (`DER++`) | $(m_{\text{rep}}, C_{\max})$ + `valid_len` $(m_{\text{rep}},)$ | `float32` / `int16` | Stored logits and historical head length $C_{q_j}$ per replay exemplar |

---

## 4. Reusable Components: Replay Buffer Manager & SOC Label-Budget Selectors

### 4.1 Algorithm 5A: Equalised-Memory `ReplayBufferManager`
To eliminate hidden memory advantages between isolated flow replay and `U5` subgraph replay, `ReplayBufferManager` enforces a single invariant: **total stored unique flow records (exemplars + context edges) never exceed budget $B$**.

```text
CLASS ReplayBufferManager(budget_B, strategy, store_subgraphs=False, L_hops=2, k_ctx=10):
    // strategy in {"random", "balanced", "herding", "derpp", "er_gnn_mf", "er_gnn_cm", "er_gnn_pi"}
    // State:
    //   exemplars: dict[flow_id -> {y_multi, origin_period, old_logits, old_C}]
    //   context_edges: dict[exemplar_flow_id -> list[context_flow_id]]  (only if store_subgraphs=True)

    METHOD update(G_p, labelled_ids, y_multi_p, model_p, active_classes, period_p):
        IF budget_B == 0:
            RETURN

        // Equalised Memory Accounting:
        // If storing L_hops subgraphs (policy U5), compute effective exemplar cap B_ex
        // so that |exemplars| + |unique_context_edges| <= budget_B
        IF store_subgraphs:
            avg_ctx <- EstimateMeanSubgraphContextSize(G_p, labelled_ids, L_hops, k_ctx)
            B_ex    <- Max(Len(active_classes), Floor(budget_B / (1.0 + avg_ctx)))
        ELSE:
            B_ex    <- budget_B

        // Compute embeddings / logits / gradients ONLY if strategy requires them
        feats_aux <- ExtractStrategyAux(strategy, model_p, G_p, labelled_ids, y_multi_p)

        // Update exemplar slots using exact strategy math (Section 3.3 & 3.4)
        new_exemplars <- SelectExemplars(self.exemplars, labelled_ids, y_multi_p,
                                         feats_aux, active_classes, B_ex, strategy)

        // Extract and strictly cap context edges if store_subgraphs == True
        IF store_subgraphs:
            ctx_map <- ExtractKHopContextEdges(G_p, new_exemplars, L_hops, k_ctx)
            ctx_map <- PruneOldestContextToExactCap(new_exemplars, ctx_map, max_total_flows=budget_B)
            self.context_edges <- ctx_map

        self.exemplars <- new_exemplars
        AssertTotalUniqueFlows(self.exemplars, self.context_edges) <= budget_B

    METHOD get_state_snapshot() -> dict:
        // Immutable serialisable snapshot saved alongside Tier-1 checkpoints for Stage 6!
        RETURN {exemplar_ids, context_flow_ids, total_unique_flows, memory_mb}
```

### 4.2 SOC Label-Budget Selectors ($b \in \{100\%, 20\%, 5\%\}$)
In Phase 5C (SOC Constraints), every budgeted update period $p \ge 2$ receives exactly $q_p(b) = \lfloor b \cdot |\mathcal{I}_p^{\text{train}}(S)| \rfloor$ labelled flows selected via Stage 4's `select_budgeted_indices()`:
1. **`Random`:** Loads Stage 4's pre-computed `budget_random` mask.
2. **`Uncertainty (Prediction Entropy)`:** Runs label-free forward inference with $f_{p-1}$ on $\mathcal{I}_p^{\text{train}}(S)$ over $\mathcal{G}_p^{\text{eval}}$, computes Shannon entropy:
   $$H(i) = -\sum_{c=0}^{C_{p-1} - 1} \hat{p}_{i, c} \ln\!\left(\hat{p}_{i, c} + 10^{-12}\right)$$
   and passes `acquisition_scores = H` to `select_budgeted_indices()`. *(This produces the exact Uncertainty Sampling benchmark that Stage 7's Explanation-Drift allocator `C4 / DTUS+` must beat!)*
3. **`Stratified-Oracle`:** Loads Stage 4's pre-computed `budget_stratified_oracle` mask (upper bound only).

---

## 5. Asymmetric Evaluation Framework: Attack Stability vs. Benign Plasticity

Standard continual learning averages forgetting across all classes equally, masking catastrophic rare-attack forgetting behind dominant benign traffic and penalising healthy adaptation to benign traffic drift. Stage 5 explicitly splits evaluation into **two operational dimensions** measured on both the **Online Prequential Stream** and a **Retrospective Validation Matrix**.

### 5.1 Dual Evaluation Matrices (Zero Confounding)
1. **Online Prequential Test-Then-Train Evaluation ($\mathbf{P}$):**
   At each period $p \in \{2, \dots, K\}$, evaluate model $f_{p-1}$ on the **entire unseen period** $\mathcal{I}_p(S)$ *before* updating on period $p$. Record:
   * Known-class Macro-F1: $\text{MacroF1}_p^{\text{online}}$ (over classes in $\mathcal{Y}^{(p-1)}$ present in $\mathcal{I}_p(S)$)
   * Binary Attack AUPRC & Binary F1 on all flows in $\mathcal{I}_p(S)$ (captures zero-day binary alarm capability even before class $c$ is seen!)
   * Benign False-Positive Rate: $\text{FPR}_p^{\text{ben}} = \frac{\sum_{i \in \mathcal{I}_p^{\text{ben}}} \mathbb{I}(\hat{y}_i^{\text{bin}} = 1)}{|\mathcal{I}_p^{\text{ben}}|}$
   * Per-class recall $r_{p, c}^{\text{online}}$ for every attack class $c$.

2. **Retrospective Validation Matrix ($\mathbf{R} \in [0, 1]^{K \times K \times C}$):**
   After completing the update at period $p \in \{1, \dots, K\}$, evaluate $f_p$ on the fixed validation split $\mathcal{I}_q^{\text{val}}(S)$ of every previously seen period $q \in \{1, \dots, p\}$ (using each period's fixed evaluation graph snapshot via `build_anchor_eval_graph` / period-$q$ graph context). Entry $R_{p, q, c}$ is the recall (or class-F1) of model $f_p$ on class $c$ in period $q$'s validation slice.
   * *Why both matrices?* $\mathbf{P}$ measures real-world streaming deployment accuracy, while $\mathbf{R}$ isolates **pure catastrophic forgetting** on fixed historical attack examples without confounding by period-to-period traffic shifts.

### 5.2 Exact Asymmetric Continual Metrics

#### Dimension 1: Attack Stability (Must Be Maximised — Forgetting Is Catastrophic)
Let $\mathcal{Y}_{\text{atk}}^{(q)} = \mathcal{Y}^{(q)} \setminus \{0\}$ denote attack classes active at period $q$, and let $\mathcal{Y}_{\text{rare}} \subseteq \mathcal{Y}_{\text{atk}}$ be the bottom-tertile attack classes by total stream prevalence.

1. **Attack-Only Backward Transfer ($\text{BWT}_{\text{attack}}$):**
   $$\text{BWT}_{\text{attack}} = \frac{1}{K - 1} \sum_{q=1}^{K-1} \frac{1}{|\mathcal{Y}_{\text{atk}}^{(q)}|} \sum_{c \in \mathcal{Y}_{\text{atk}}^{(q)}} \left(R_{K, q, c} - R_{q, q, c}\right) \in [-1, 1]$$
   *(Negative values quantify catastrophic attack forgetting; values near $0$ indicate high attack stability.)*

2. **Maximum Attack Forgetting ($\text{Fgt}_{\text{attack}}$):**
   $$\text{Fgt}_{\text{attack}} = \frac{1}{|\mathcal{Y}_{\text{atk}}|} \sum_{c \in \mathcal{Y}_{\text{atk}}} \max_{p \in \{p_{\text{first}}(c), \dots, K-1\}} \left(\bar{R}_{p, c} - \bar{R}_{K, c}\right)$$
   where $\bar{R}_{p, c}$ is mean validation recall of attack class $c$ across its seen periods up to $p$.

3. **Rare-Attack Recall Retention ($\text{RAR}$):** Mean $\bar{R}_{K, c}$ strictly over $c \in \mathcal{Y}_{\text{rare}}$.

4. **Zero-Shot Return Recall (Scenario `S3` Specific):** Let $p_{\text{ret}} = \min \mathcal{P}_{\text{ret}}$ be the first return period after blackout $\mathcal{P}_{\text{gap}}$. Measure online recall on recurring classes $\mathcal{Y}_{\text{rec}}$ **before** updating on $p_{\text{ret}}$:
   $$\text{ZSRR}_{\text{S3}} = \frac{1}{|\mathcal{Y}_{\text{rec}}|} \sum_{c \in \mathcal{Y}_{\text{rec}}} r_{p_{\text{ret}}, c}^{\text{online}}(f_{p_{\text{ret}} - 1})$$

5. **Time-to-Recover ($T_{\text{rec}}$ in `S2` and `S3`):** For each emerging/returning class $c$ arriving at $p_0$, the minimum number of update periods $\delta \ge 0$ until online recall reaches $90\%$ of the `Joint-Offline` upper bound at the same period:
   $$T_{\text{rec}}(c) = \min\left\{\delta \in \{0, \dots, K - p_0\} \;\middle|\; r_{p_0 + \delta, c}^{\text{online}} \ge 0.90 \cdot r_{p_0 + \delta, c}^{\text{joint}}\right\}$$
   (capped at $K - p_0 + 1$ if never reached).

#### Dimension 2: Benign Plasticity (Controlled Adaptation Reduces False Alarms)
1. **Mean & Peak Online Benign FPR:**
   $$\overline{\text{FPR}}_{\text{ben}} = \frac{1}{K - 1} \sum_{p=2}^{K} \text{FPR}_p^{\text{ben}}, \qquad \text{FPR}_{\text{peak}} = \max_{p \in \{2, \dots, K\}} \text{FPR}_p^{\text{ben}}$$
2. **Benign Plasticity Gain (Forward Transfer vs. Frozen Model $f_1$):**
   $$\text{FWT}_{\text{ben}} = \frac{1}{K - 1} \sum_{p=2}^{K} \left(\text{FPR}_p^{\text{ben}}(f_1) - \text{FPR}_p^{\text{ben}}(f_{p-1})\right)$$
   *Interpretation:* $\text{FWT}_{\text{ben}} > 0$ proves that continual updating successfully adapts to benign traffic drift and lowers false alarms relative to a static detector; $\text{FWT}_{\text{ben}} < 0$ warns that updates are destabilising benign boundaries (e.g., due to stale edges in `U2` or label delay).
3. **Asymmetric Stability–Plasticity Score ($\text{ASPS}$):** Composite ranking metric used alongside the full disaggregated tables:
   $$\text{ASPS} = \overline{\text{MacroF1}}^{\text{online}} - \max\!\left(0, -\text{BWT}_{\text{attack}}\right) - 2.0 \cdot \overline{\text{FPR}}_{\text{ben}}$$

#### Dimension 3: Cost & Statistical Rigor
* **Cost per Update Period:** Wall-clock update seconds ($t_{\text{upd}, p}$), peak GPU VRAM ($\text{VRAM}_{\text{peak}}$ in MB), total stored flows/edges in policy+replay state ($|\mathcal{E}_p^{U}| + |\mathcal{B}_p|$), and total analyst labels consumed.
* **Statistics:** Every cell in the main comparison is executed across $S = 5$ independent seeds (`[42, 43, 44, 45, 46]`). Report `mean ± std`, $95\%$ paired bootstrap CIs ($B = 1000$), pairwise Wilcoxon signed-rank tests with **Holm–Bonferroni** family-wise error correction, and Cliff's $\delta$ effect sizes.

---

## 6. Compute-Tractable 5-Phase Execution Matrix & Tiered Checkpoint Contract

Running the unconstrained Cartesian product of all factors would exceed $15{,}000$ multi-period GNN runs. Stage 5 instead executes a **5-Phase Factorised Matrix** ($\sim 450$–$600$ well-targeted runs per primary dataset) that covers every research question in Section 10 of the Study Plan without redundant sweeps:

| Phase | Scope & Factors Tested | Fixed Controls | Primary Output |
| :--- | :--- | :--- | :--- |
| **Phase 5A: Policy & Bound Grid** | `Frozen`, `Naive-FT`, `Sliding-Retrain` ($W \in \{1, 3\}$), `Joint-Offline` $\times$ Policies `U1`, `U2`, `U3` ($\text{TTL} \in \{1, 3, 6\}$), `U4` $\times$ `S1`, `S2`, `S3` | `E-GraphSAGE`, $K=5$, $b=100\%$, $d=0$, 5 seeds | Reference bounds, best `U3` TTL ($\text{TTL}^*$), `Joint-Offline` checkpoints for Stage 6 |
| **Phase 5B: Continual Methods $\times$ Policies Showdown** | All 7 CL methods (`EWC`, `TWP`, `Replay-Random`, `Replay-Balanced`, `Replay-Herding`, `DER++`, `ER-GNN`) $\times$ Applicable policies (`U1`, `U2`, `U3`($\text{TTL}^*$), `U4`, `U5`) $\times$ `S1`, `S2`, `S3` *(CL hyper-params $\lambda, r, \alpha, \beta$ selected once on Period $1 \to 2$ Val in `S2`, then frozen!)* | `E-GraphSAGE`, $K=5$, $b=100\%$, $d=0$, $B=5\text{k}$, 5 seeds | Full RQ3 ranking, **Attack Stability vs. Benign Plasticity** table, **`C1` Trigger Audit** |
| **Phase 5C: Realistic Operational Stress Tests** | Top-4 CL$\times$Policy winners + `Frozen` + `Naive-FT` across: (1) **Label Budgets** $b \in \{20\%, 5\%\}$ with `Random` vs. `Prediction-Entropy` vs. `Oracle`; (2) **Label Delay** $d = 1$; (3) **Memory Scaling** $B \in \{1\text{k}, 5\text{k}, 20\text{k}\}$; (4) **Fine Cadence** $K = 10$ | `E-GraphSAGE`, `S1` & `S2` (plus `S3` for $K=10$), 5 seeds | Operational Pareto frontier, Entropy-sampling baseline for Stage 7 `C4` |
| **Phase 5D: Architecture Generalisation** | Top-3 CL$\times$Policy pairs + `Frozen` + `Joint-Offline` across `E-GAT`, `GINE` (plus `HeteroSAGE` if $G^* = \text{G5}$, optional `TGN` if $G^* = \text{G1}$) | $K=5$, `S1` & `S2`, $b=100\%$, $d=0$, $B=5\text{k}$, 5 seeds | Confirms RQ3 rankings hold across attention/expressive GNN backbones |
| **Phase 5E: `C1` Trigger Audit & Stage 6 Handoff** | Compare `Replay-Balanced` / `DER++` (isolated flow replay under `U1`/`U3`) vs. `ER-GNN` / `Replay-Balanced` with `U5` subgraph replay under equalised budget $B$ | Paired bootstrap CI ($B=1000$) on $\text{BWT}_{\text{attack}}$ & $\overline{\text{MacroF1}}^{\text{online}}$ | Formal `C1_TRIGGERED` boolean decision + verified Tier-1 checkpoint bundle for Stage 6 |

### 6.1 Tiered Checkpoint Retention Policy (Strict Contract for Stage 6)
To guarantee Stage 6 has every checkpoint and graph state needed for the **$2 \times 2$ Weight-vs-Policy Drift Decomposition** without exhausting disk space:
* **Tier-1 (Full Trajectory Saved — `checkpoints/tier1/{run_id}/`):** For **all 5 seeds** of the Stage-6 XAI Panel—(`Frozen`, `Naive-FT`, `Joint-Offline`, best Regularisation `EWC`/`TWP`, best Flow Replay `Replay-Balanced`/`DER++`, best Graph Replay `ER-GNN`) crossed with (`U1`, `U2`, `U3`($\text{TTL}^*$), `U4`, `U5`) across `S1`, `S2`, `S3` ($K=5$) and top-3 pairs at $K=10$—save **every period** $p \in \{1, \dots, K\}$:
  1. Model state dict `model_p{p}.pt` (includes exact head dimension $C_p$ and active class list $\mathcal{Y}^{(p)}$).
  2. Policy state snapshot `policy_state_p{p}.pt` (active edge IDs, `U4` node embedding table $\mathbf{M}_p$, `U5` replay-subgraph IDs) so Stage 6 can deterministically reconstruct $\mathcal{G}_p^{U}$ via `build_anchor_eval_graph()`.
* **Tier-2 (Metrics & Predictions Only):** All hyper-parameter screening trials, `U3` non-optimal TTLs, and memory-scaling runs store full JSON metrics and per-period predictions, deleting intermediate `.pt` weights after evaluation.

### 6.2 Formal `C1` (Topology-Aware Replay) Trigger Criterion (Handoff to Stage 7)
Stage 5 computes the exact empirical trigger for Stage 7's custom algorithm `C1`:
* **`C1_TRIGGERED = True`** if **either**:
  1. Under equalised memory budget $B = 5\text{k}$, subgraph replay (`U5`) beats isolated flow replay (`U1`/`U3` with identical exemplar selector) on $\text{BWT}_{\text{attack}}$ or $\overline{\text{MacroF1}}^{\text{online}}$ with $95\%$ paired bootstrap $\text{CI}_{\text{lo}} > 0$; **OR**
  2. Stage 5 error forensics confirm that $> 50\%$ of forgotten attack validation flows in $\mathbf{R}$ under `U1`/`U3` replay had expired $1$-hop attack neighbours (forgetting traces directly to lost topological context).

---

## 7. End-to-End Pseudocode (Stage 5)

```text
ALGORITHM RunSingleContinualEpisode(dataset_id, arch, method_cfg, policy_id, scenario_S,
                                      K, label_budget_b, label_delay_d, budget_B,
                                      selector_mode, seed, save_tier1=False):
    // ---------------------------------------------------------
    // 5.0 Load Frozen Stages 1-4 Artifacts & Initialise Engines
    // ---------------------------------------------------------
    topo, labels, X_raw, X_sc, prep <- LoadStage1Artifacts(dataset_id, K=K)
    recipe                          <- LoadStage2Recipe(dataset_id)
    task_cfg                        <- LoadStage3Task(dataset_id)
    proto, stream_mask, sched, hparams <- LoadStage4Protocol(dataset_id, K, scenario_S, arch)

    policy_engine <- GraphPolicyEngine(policy_id, topo, X_raw, X_sc, prep, recipe, proto, K)
    replay_buf    <- ReplayBufferManager(budget_B, strategy=method_cfg.buf_strategy,
                                         store_subgraphs=(policy_id == "U5"), L_hops=task_cfg.L_star)
    reg_state     <- InitRegulariserState(method_cfg)   // Empty Fisher/TWP tables

    // Initialise Period-1 model with Stage 3 Expandable Head
    active_classes <- sched[1]["active"]                // Initial class vocabulary Y^(1)
    model <- BuildGNNWithExpandableHead(arch, hparams, task_cfg, num_classes=Len(active_classes), seed=seed)

    // Pre-build fixed validation snapshots for Retrospective Matrix R
    retro_val_slices <- {}
    online_logs      <- []
    retro_matrix_R   <- Zeros(K, K, num_total_classes)
    delayed_queue    <- None                            // Holds period (p-1) labels when d == 1

    // ---------------------------------------------------------
    // 5.1 Period 1: Initial Training & Baseline Calibration
    // ---------------------------------------------------------
    idx_1_tr  <- GetPeriodIndices(labels, stream_mask, K, p=1, split="train")
    idx_1_val <- GetPeriodIndices(labels, stream_mask, K, p=1, split="val")
    G_1_tr, state_1 <- policy_engine.step(period_p=1, flow_ids=idx_1_tr, replay_state=None)
    G_1_val         <- policy_engine.build_eval_graph(period_p=1, flow_ids=idx_1_val, state=state_1)

    t0, vram0 <- StartResourceMonitor()
    model <- TrainFromScratch(model, G_1_tr, idx_1_tr, G_1_val, idx_1_val, active_classes, hparams)
    cost_1 <- StopResourceMonitor(t0, vram0)

    // Populate initial replay buffer, U4 node state, and EWC/TWP importance
    IF policy_id == "U4":
        state_1 <- policy_engine.update_u4_memory(model, G_1_tr, state_1)
    replay_buf.update(G_1_tr, idx_1_tr, labels.y_multi[idx_1_tr], model, active_classes, period_p=1)
    reg_state <- UpdateImportanceMatrices(method_cfg, model, G_1_tr, idx_1_tr, reg_state)

    retro_val_slices[1] <- (idx_1_val, G_1_val)
    retro_matrix_R[1, 1, :] <- EvaluatePerClassRecall(model, G_1_val, idx_1_val, labels)
    IF save_tier1:
        SaveTier1Snapshot(run_id, p=1, model, state_1, replay_buf.get_state_snapshot(), active_classes)

    // ---------------------------------------------------------
    // 5.2 Chronological Test-Then-Train Loop (Periods p = 2..K)
    // ---------------------------------------------------------
    prev_state <- state_1
    FOR p IN 2..K:
        idx_p_all <- GetPeriodIndices(labels, stream_mask, K, p=p, split="all")
        idx_p_tr  <- GetPeriodIndices(labels, stream_mask, K, p=p, split="train")
        idx_p_val <- GetPeriodIndices(labels, stream_mask, K, p=p, split="val")

        // STEP 1: STRICT UNSEEN ONLINE TEST (f_{p-1} scores period p BEFORE any update!)
        G_p_eval, eval_state <- policy_engine.build_streaming_eval_graph(
            period_p=p, flow_ids=idx_p_all, prev_state=prev_state, replay_state=replay_buf.get_state_snapshot()
        )
        probs_p_online <- PredictProbs(model, G_p_eval, idx_p_all)
        online_metrics <- ComputeOnlineMetrics(probs_p_online, labels[idx_p_all], active_classes, p)
        online_logs.Append(online_metrics)

        // STEP 2: LABEL BUDGET SELECTION (Zero Future Leakage)
        q_p <- ComputeBudgetCount(Len(idx_p_tr), label_budget_b)
        IF selector_mode IN ["random", "stratified_oracle"]:
            selected_p <- LoadStage4BudgetMask(dataset_id, K, scenario_S, p, label_budget_b, selector_mode, seed)
        ELSE IF selector_mode == "entropy":
            H_scores   <- ComputePredictionEntropy(probs_p_online[MapToTrain(idx_p_tr)])
            selected_p <- select_budgeted_indices(idx_p_tr, H_scores, budget_q=q_p, tie_break_seed=seed)

        // STEP 3: HANDLE LABEL DELAY (d in {0, 1})
        IF label_delay_d == 0:
            upd_ids, upd_val_ids, upd_period <- selected_p, idx_p_val, p
        ELSE:   // d == 1: labels from period p are queued; train on period (p-1)'s delayed labels
            IF delayed_queue IS None:           // At p=2, Period 1 already trained -> skip weight update
                delayed_queue <- (selected_p, idx_p_val, p)
                upd_ids <- Empty()
            ELSE:
                upd_ids, upd_val_ids, upd_period <- delayed_queue
                delayed_queue <- (selected_p, idx_p_val, p)

        // STEP 4: MODEL UPDATE & HEAD EXPANSION (if new classes exist in upd_ids)
        G_p_upd, state_p <- policy_engine.step(
            period_p=p, flow_ids=idx_p_tr, replay_state=replay_buf.get_state_snapshot(), prev_state=prev_state
        )

        t0, vram0 <- StartResourceMonitor()
        IF Len(upd_ids) > 0 AND method_cfg.id != "Frozen":
            observed_classes <- Unique(labels.y_multi[upd_ids])
            new_classes      <- Sort(observed_classes \ Set(active_classes))
            IF Len(new_classes) > 0:
                model     <- ExpandModelHeadPreservingLogits(model, delta_C=Len(new_classes))
                reg_state <- ZeroPadImportanceForNewClasses(reg_state, delta_C=Len(new_classes))
                active_classes <- active_classes + new_classes

            IF method_cfg.id == "Joint-Offline":
                all_hist_ids <- Union(AllArrivedLabelsUpTo(upd_period))
                G_joint      <- policy_engine.build_cumulative_graph(up_to_period=upd_period)
                model        <- RetrainFromScratch(arch, hparams, task_cfg, G_joint, all_hist_ids, active_classes, seed)
            ELSE IF method_cfg.id == "Sliding-Retrain":
                win_ids <- Union(ArrivedLabelsInWindow(upd_period, W=method_cfg.W))
                G_win   <- policy_engine.build_window_graph(upd_period, W=method_cfg.W)
                model   <- RetrainFromScratch(arch, hparams, task_cfg, G_win, win_ids, active_classes, seed)
            ELSE:
                // Continual Update (Naive-FT, EWC, TWP, Replay-*, DER++, ER-GNN)
                model <- ContinualUpdateStep(model, method_cfg, G_p_upd, upd_ids, upd_val_ids,
                                             replay_buf, reg_state, active_classes, hparams)

            // Post-update state refreshes
            replay_buf.update(G_p_upd, upd_ids, labels.y_multi[upd_ids], model, active_classes, period_p=upd_period)
            reg_state <- UpdateImportanceMatrices(method_cfg, model, G_p_upd, upd_ids, reg_state)

        IF policy_id == "U4":
            state_p <- policy_engine.update_u4_memory(model, G_p_upd, state_p)
        cost_p <- StopResourceMonitor(t0, vram0)

        // STEP 5: RETROSPECTIVE FORGETTING EVALUATION (Matrix R) & TIER-1 SAVE
        G_p_val <- policy_engine.build_eval_graph(period_p=p, flow_ids=idx_p_val, state=state_p)
        retro_val_slices[p] <- (idx_p_val, G_p_val)
        FOR q IN 1..p:
            q_val_ids, G_q_val <- retro_val_slices[q]
            retro_matrix_R[p, q, :] <- EvaluatePerClassRecall(model, G_q_val, q_val_ids, labels)

        IF save_tier1:
            SaveTier1Snapshot(run_id, p=p, model, state_p, replay_buf.get_state_snapshot(), active_classes)
        prev_state <- state_p

    // ---------------------------------------------------------
    // 5.3 Compute Asymmetric Metrics (Attack Stability vs. Benign Plasticity)
    // ---------------------------------------------------------
    summary <- ComputeAsymmetricContinualMetrics(online_logs, retro_matrix_R, sched, costs)
    RETURN summary, online_logs, retro_matrix_R
```

```text
ALGORITHM Stage5_ExecuteFullBenchmark(dataset_id, seeds=[42, 43, 44, 45, 46]):
    // Phase 5A: Reference Bounds x Policies (U1, U2, U3[1,3,6], U4) -> Freeze TTL*
    res_5A <- RunPhase5A_BoundsAndPolicies(dataset_id, seeds)
    TTL_star <- SelectBestU3TTL(res_5A, criterion="ASPS_on_S1_S2")

    // Phase 5B: Screen CL Hyper-Parameters once on Period 1->2 Val in S2, then Full Showdown
    cl_hparams <- ScreenCLHyperparamsPeriod1To2Val(dataset_id, TTL_star)
    res_5B     <- RunPhase5B_FullCLxPolicyShowdown(dataset_id, cl_hparams, TTL_star, seeds, save_tier1=True)

    // Phase 5C: Operational Stress Tests (b in {20%, 5%}, d=1, B in {1k,5k,20k}, K=10)
    top_pairs <- RankTopCLPolicyPairs(res_5B, top_k=4)
    res_5C    <- RunPhase5C_OperationalConstraints(dataset_id, top_pairs, TTL_star, seeds)

    // Phase 5D: Architecture Robustness (E-GAT, GINE, optional HeteroSAGE / TGN)
    res_5D    <- RunPhase5D_BackboneRobustness(dataset_id, top_pairs[:3], TTL_star, seeds)

    // Phase 5E: Statistical Tests (Wilcoxon + Holm + Bootstrap CI), C1 Trigger Audit & Exit Gate
    stats_tables <- ComputePairwiseStatsWithHolmCorrection(res_5A, res_5B, res_5C, res_5D)
    c1_audit     <- EvaluateC1TriggerCriterion(res_5B, B=5000)

    SaveStage5Artifacts(dataset_id, res_5A, res_5B, res_5C, res_5D, stats_tables, c1_audit, TTL_star)
    RunStage5ExitGateAssertions(dataset_id)
    RETURN stage5_manifest
```

---

## 8. Output Artifact Contract & Reusable Library Interfaces (Stages 6 & 7)

Every dataset writes an immutable directory under `artifacts/stage5/{dataset_id}/`. Stage 6 reads Tier-1 checkpoints and policy states directly to run explanation drift and the $2 \times 2$ decomposition; Stage 7 reads Stage 5's `C1` trigger audit, `Entropy` budget baselines, and online F1 trajectories (`online_trajectories.parquet`) for lead-lag forgetting prediction.

```text
artifacts/stage5/{dataset_id}/
├── stage5_manifest.json              # Frozen TTL*, screened CL hparams, Tier-1 run index, C1 trigger verdict
├── continual_results_summary.parquet # One row per (phase, arch, method, policy, S, K, b, d, B, seed)
├── online_trajectories.parquet       # Per-period online Macro-F1, Binary AUPRC, Benign FPR, per-class recall
├── retro_forgetting_matrices.npz     # Exact R (K, K, C) tensors per run (for forgetting & Stage 7 lead-lag)
├── statistical_comparisons.json      # Paired bootstrap CIs, Wilcoxon p-values (Holm-adjusted), Cliff's delta
├── c1_trigger_audit.json             # Subgraph U5 vs. Flow replay CI + expired-neighbour error forensics
├── test_eval_log.jsonl               # Append-only audit log of every online test-then-train evaluation
└── checkpoints/
    └── tier1/{run_id}/               # Saved for all 5 seeds of the Stage-6 XAI Panel
        ├── run_meta.json             # Exact (arch, method, policy, S, K, b, d, B, seed)
        ├── model_p1.pt ... model_pK.pt
        ├── policy_state_p1.pt ... policy_state_pK.pt
        └── replay_snapshot_p1.json ... replay_snapshot_pK.json
```

### 8.1 Canonical `stage5_manifest.json` Schema (Read by Stages 6 & 7)
```json
{
  "dataset_id": "unsw_v3",
  "optimal_u3_ttl": 3,
  "screened_cl_hparams": {
    "EWC": {"lambda": 1000.0},
    "TWP": {"lambda": 100.0, "beta_topo": 0.5},
    "Replay-Balanced": {"replay_ratio": 0.5},
    "DER++": {"alpha": 0.5, "beta": 0.5},
    "ER-GNN": {"selection": "CM"}
  },
  "best_methods_by_family": {
    "regularisation": "TWP",
    "flow_replay": "DER++",
    "graph_replay": "ER-GNN"
  },
  "tier1_xai_panel_run_ids": ["..."],
  "c1_trigger_verdict": {
    "triggered": true,
    "u5_vs_flow_bwt_ci": [0.02, 0.08],
    "expired_neighbour_forgetting_share": 0.61
  }
}
```

### 8.2 Reusable Library Contracts (Shared with Stage 7)
Stage 5 exports two modular classes so Stage 7 can implement custom algorithms `C1`–`C4` by overriding only the buffer selector, regulariser term, or update scheduler:
1. **`ReplayBufferManager`:** Supports plugging in `C1` (Topology-Aware Replay) and `C2` (Explanation-Guided Replay priority scoring) via a single custom `score_exemplars()` hook.
2. **`ContinualUpdateStep()`:** Accepts an optional `extra_loss_fn(model, G_p, anchor_batch)` hook for `C3` (Attribution-Consistency Regulariser) and an optional `should_update_fn(period_p, unlabelled_graph)` gate for `C4` (`DTUS+`).

---

## 9. Automated Exit Gate (Verification Checklist Before Stage 6)

Stage 5 is marked **COMPLETE** only when all 9 automated assertions pass:

1. **Strict Test-Then-Train Discipline:** Assert that for every run in `online_trajectories.parquet`, Period-$p$ online predictions were logged with checkpoint hash matching `model_p{p-1}` *before* any Period-$p$ gradient update occurred.
2. **Label-Delay ($d = 1$) Isolation:** Unit-test `RunSingleContinualEpisode(..., label_delay_d=1)` by asserting `model_p2` weights are bit-for-bit identical to `model_p1` (zero Period-2 label access at $p = 2$) and verifying Period-$p$ labels are never read before period $p + 1$.
3. **Equalised Memory Cap Integrity:** Assert `total_unique_flows <= budget_B` across every period and every `ReplayBufferManager` snapshot—including `U5` subgraph replay (`exemplars + context_edges <= B`).
4. **Scenario `S2` Expandable-Head Invariance:** Assert that immediately after head expansion at period $p$, logits on existing classes $0 \dots C_{p-1}-1$ match the pre-expansion model within $< 10^{-6}$, and `EWC`/`TWP` importance tensors match updated parameter shapes with zero `NaN`s.
5. **Stage 6 CLEX Reference Completeness:** Assert `Joint-Offline` Tier-1 checkpoints exist for all periods $p \in \{1, \dots, K\}$ across all 5 seeds in `S1`, `S2`, and `S3` ($K=5$) and top $K=10$ runs.
6. **Stage 6 $2 \times 2$ Reloadability Dry Run:** Reload a sample of Tier-1 checkpoints (`model_p{p-1}.pt`, `model_p{p}.pt`) and policy states (`policy_state_p{p-1}.pt`, `policy_state_p{p}.pt`) across all 5 policies (`U1`–`U5`), invoke Stage 4's `build_anchor_eval_graph()`, and assert all four $2 \times 2$ evaluations—$f_{p-1}(G_{p-1})$, $f_p(G_{p-1})$, $f_{p-1}(G_p)$, $f_p(G_p)$—execute with finite logits on $100\%$ of Stage 4 anchors.
7. **Asymmetric Metric Sanity:** Assert `BWT_attack`, `FWT_ben`, `FPR_ben`, `ZSRR_S3`, and `ASPS` are finite across all completed runs, and verify `Joint-Offline` $\ge$ `Naive-FT` on Period-$K$ retrospective validation recall (sanity check on continual pipeline).
8. **Zero Test-Period Hyper-Parameter Leakage:** Assert `screened_cl_hparams` was tuned exclusively on Period $1 \to 2$ validation slices (`split == 1`) and remained frozen across Periods $3 \dots K$.
9. **Audit & Schema Completeness:** Assert `stage5_manifest.json`, `c1_trigger_audit.json`, and `statistical_comparisons.json` validate cleanly with Holm-corrected $p$-values and non-empty `tier1_xai_panel_run_ids`.
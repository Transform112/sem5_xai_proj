# Stage 3 Technical Guide: Actionable Tasks & Attack Chains (RQ2)

**Project:** Updating Graph-Based Intrusion Detectors Under Drift on NetFlow v3  
**Document:** Stage 3 of 7 | **Status:** Pre-Implementation Specification (v1.0)  
**Inputs:** Immutable Stage 1 artifacts (`artifacts/stage1/{dataset_id}/`) + Stage 2 frozen recipe (`artifacts/stage2/{dataset_id}/`)  
**Outputs:** Cross-task reliability comparison (`T-Flow`, `T-Host`, `T-Subgraph`), stepping-stone prevalence & multi-stage chain evaluation, reusable task-head/chain-extractor contracts, and the **Frozen Task Formulation** (`frozen_stage3_task.json`) consumed by Stages 4–7.

---

## 1. Stage 3 Objectives, Consumed Contract & Scope Boundaries

Stage 3 directly answers **RQ2**: *Which actionable GNN task formulation stays reliable under chronological streaming and supports detection of multi-hop attack chains?*

> **Scope Note on Custom Algorithms:** Continual-learning custom algorithms (`C1`–`C4`) are **not** built in Stage 3 (they are gated and constructed in Stage 7). However, because NetFlow v3 lacks ground-truth multi-stage chain labels, Stage 3 introduces a deterministic, reusable **Causal Proxy-Chain Extractor** (formally specified in Section 3.1 before the main pipeline pseudocode).

### 1.1 Deliberate Exclusion (Literature-Backed)
* **Excluded:** Whole-window (graph-level) classification. As documented in the Study Plan (Section 3.2), SOC operational literature (Bilot et al., 2023) establishes that coarse window-level alarms are non-actionable because they fail to isolate the malicious flow, host, or campaign.
* **Retained Actionable Tasks:**
  1. **`T-Flow` (Flow-Level Alerting):** Native per-flow classification (edge classification on host/endpoint graphs, or flow-node classification if Stage 2 froze `G3`/`G6`).
  2. **`T-Host` (Host-Level Triage / Quarantine):** Windowed per-host classification to identify compromised or attacking hosts.
  3. **`T-Subgraph` (Campaign / Chain-Level Alerting):** Subgraph classification over $k$-hop host ego-neighbourhoods and directed stepping-stone chains.

### 1.2 Consumed Artifacts (Read-Only from Stages 1 & 2)

| Source | Artifact | Shape / Type | Stage 3 Usage |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `topology.parquet` | $(N, 10)$, `int64`/`int32` | Timestamps (`t_start_ms`, `t_end_ms`) and anonymised IDs (`src_node_id`, `dst_node_id`) for windowing, host labels, and stepping-stone chain extraction |
| **Stage 1** | `labels_and_periods.parquet` | $(N, 7)$, `int64`/`int16`/`int8` | Flow targets (`y_bin`, `y_multi`) and chronological partitions (`period_K5`, `split_K5`) |
| **Stage 1** | `X_raw_imputed_K5.npy` & `X_scaled_K5.npy` | $(N, d_{\text{F1}})$, `float32` | Unscaled (for node aggregation) and frozen-scaled flow features $\tilde{\mathbf{X}}$ |
| **Stage 1** | `preprocessor_K5.json` | JSON | Feature masks (`m_F1`, `m_F2`, `m_F6`), Period-1 priors $\boldsymbol{\pi}^{(1)}$, and class weights $\mathbf{w}^{(1)}$ |
| **Stage 2** | `frozen_stage2_recipe.json` | JSON | Winning graph $G^*$, parameters, feature mask $F^*$, node feature config $N^*$, loss type, `prediction_unit`, and `frozen_node_scaler` |
| **Stage 2** | `build_graph()` library interface | Shared function | Stateless graph constructor guaranteeing aligned `flow_id` tensors |

### 1.3 Chronological Split & Quarantine Discipline
Stage 3 preserves the exact anti-leakage boundary from Stage 2:
* **Train ($\mathcal{I}_{\text{tr}}$):** Period 1 Train (`period_K5 == 1` and `split_K5 == 0`).
* **Validation ($\mathcal{I}_{\text{val}}$):** Period 1 Val (`period_K5 == 1` and `split_K5 == 1`). Used for early stopping, depth selection, and threshold calibration.
* **Test ($\mathcal{I}_{\text{te}}$):** Period 2 Full (`period_K5 == 2`). Logged strictly in `test_eval_log.jsonl`.
* **Quarantined Periods:** Periods $3, 4, 5$ remain **completely untouched** (neither trained, evaluated, nor prevalence-audited) so Stages 4–7 remain unbiased.

---

## 2. Mathematical Formulations & Tensor Shapes of Actionable Tasks

Let $G^*$ denote the frozen graph construction from Stage 2, $F^*$ the frozen feature mask (dimension $d_{F^*}$), and $N^*$ the frozen node-feature configuration (dimension $d_{N^*}$). All three tasks share the same base `E-GraphSAGE` / `GraphSAGE` / `HeteroSAGE` message-passing encoder from Stage 2 with hidden dimension $h = 128$ and configurable hop depth $L \in \{1, 2, 3\}$.

### 2.1 Task 1: `T-Flow` (Per-Flow Classification — Primary Granularity)
* **Prediction Unit:** Individual network flow $i \in \mathcal{I}$, keyed by `flow_id`.
* **Graph Input:** Directly consumes Stage 2's frozen graph $G^*$ via `build_graph()`.
* **Labels (Native):**
  * Binary: $y_i^{\text{bin}} \in \{0, 1\}$.
  * Known-class multi-class: $y_i^{\text{multi}} \in \mathcal{Y}_1$ (classes observed in $\mathcal{I}_{\text{tr}}$).
* **Readout Equation:**
  * If `recipe.prediction_unit == "edge"` ($G^* \in \{\text{G1}, \text{G2}, \text{G4}, \text{G5}\}$):
    $$\mathbf{z}_i^{\text{flow}} = \mathbf{W}_{\text{cls}, 2} \operatorname{ReLU}\!\left(\mathbf{W}_{\text{cls}, 1} \Big[\mathbf{h}_{u_i}^{(L)} \;\big\|\; \mathbf{h}_{v_i}^{(L)} \;\big\|\; \tilde{\mathbf{x}}_i\Big]\right) \in \mathbb{R}^{|\mathcal{Y}_1|}$$
  * If `recipe.prediction_unit == "flow_node"` ($G^* \in \{\text{G3}, \text{G6}\}$):
    $$\mathbf{z}_i^{\text{flow}} = \mathbf{W}_{\text{cls}, 2} \operatorname{ReLU}\!\left(\mathbf{W}_{\text{cls}, 1} \Big[\mathbf{h}_i^{(L)} \;\big\|\; \tilde{\mathbf{x}}_i\Big]\right) \in \mathbb{R}^{|\mathcal{Y}_1|}$$
* **Data Shapes:**
  * Node states $\mathbf{H}^{(L)}$: $(V, 128)$ (`float32`).
  * Logits $\mathbf{Z}^{\text{flow}}$: $(E, |\mathcal{Y}_1|)$ (`float32`), aligned 1-to-1 with `flow_id` $(E,)$.

### 2.2 Task 2: `T-Host` (Windowed Host Triage / Quarantine)
In continuous network traffic, assigning a single static label to a host across an entire multi-hour period creates severe false-positive lock-in (one transient scan permanently marks a shared NAT/server host as malicious). Therefore, `T-Host` operates over **tumbling operational triage windows** of duration $\Delta_{\text{host}} = 300\text{ s}$ ($5$ minutes; or matched to $G^*$'s window $\Delta^*$ if $G^* = \text{G4}$):

$$w(i) = \left\lfloor \frac{t_i^{\text{start}} - t_{\min}^{\text{start}}}{\Delta_{\text{host}}} \right\rfloor$$

* **Graph Representation:** Within each non-empty window $w$, construct a host multigraph $\mathcal{G}_w^{\text{host}} = (\mathcal{V}_w, \mathcal{E}_w)$ using Stage 2's frozen feature mask $F^*$, node feature config $N^*$, and `frozen_node_scaler` (if $G^* \in \{\text{G3}, \text{G6}\}$, `T-Host` builds a `G1`-style host multigraph over the identical flows in window $w$ so hosts exist as explicit nodes).
* **Derived Host Labels (Strictly Per-Window):**
  For every host $v \in \mathcal{V}_w$, let $\mathcal{E}_{\text{out}, w}(v)$ be the flows sourced by $v$ in window $w$.
  1. **Binary Triage Label (Primary — Source-Malicious):**
     $$y_{v, w}^{\text{host, bin}} = \mathbb{I}\!\left(\sum_{e \in \mathcal{E}_{\text{out}, w}(v)} y_e^{\text{bin}} \ge 1\right) \in \{0, 1\}$$
     *(Sensitivity Check: Also log an "Any-Involvement" variant including $\mathcal{E}_{\text{in}, w}(v)$ to quantify victim-vs-attacker separation.)*
  2. **Multi-Class Triage Label (Dominant Attack):**
     If $y_{v, w}^{\text{host, bin}} = 0$, set $y_{v, w}^{\text{host, multi}} = 0$ (`Benign`). Otherwise, assign the mode among outgoing attack labels $\{y_e^{\text{multi}} \mid e \in \mathcal{E}_{\text{out}, w}(v),\; y_e^{\text{bin}} = 1\}$, breaking ties in favour of the **rarest attack class** in Period 1 ($\arg\min_c \pi_c^{(1)}$) so rare exploits are not drowned out by concurrent scanning.
  3. **Multi-Label Attack Vector (Diagnostic):** $\mathbf{y}_{v, w}^{\text{host, ml}} \in \{0, 1\}^{|\mathcal{Y}_1| - 1}$, where entry $c$ is $1$ iff host $v$ sourced class $c$ in window $w$.
* **Readout Equation:**
  $$\mathbf{z}_{v, w}^{\text{host}} = \mathbf{W}_{\text{host}, 2} \operatorname{ReLU}\!\left(\mathbf{W}_{\text{host}, 1} \Big[\mathbf{h}_{v, w}^{(L)} \;\big\|\; \mathbf{x}_{v, w}\Big]\right) \in \mathbb{R}^{|\mathcal{Y}_1|}$$
* **Data Shapes:**
  * Batched window graph nodes: $V_{\text{total}} = \sum_w |\mathcal{V}_w|$.
  * Host logits $\mathbf{Z}^{\text{host}}$: $(V_{\text{total}}, |\mathcal{Y}_1|)$ (`float32`), keyed by `(host_id, window_id)` of shape $(V_{\text{total}}, 2)$ (`int64`).
* **Crucial Cross-Task Control (`T-Flow` Induced Host Triage):**
  To test whether a dedicated Host GNN outperforms simply aggregating a Flow GNN's outputs, compute the **Flow-Induced Host Attack Probability** from `T-Flow`'s calibrated attack probabilities $\hat{p}_e^{\text{atk}} = 1 - \hat{p}_{e, 0}$:
  $$\hat{p}_{v, w}^{\text{induced, max}} = \max_{e \in \mathcal{E}_{\text{out}, w}(v)} \hat{p}_e^{\text{atk}}, \qquad \hat{p}_{v, w}^{\text{induced, nor}} = 1 - \prod_{e \in \mathcal{E}_{\text{out}, w}(v)} \big(1 - \hat{p}_e^{\text{atk}}\big)$$
  If `T-Flow` induced aggregation matches or beats native `T-Host`, flow classification subsumes host triage without needing a second model.

### 2.3 Task 3: `T-Subgraph` (Campaign & Chain-Level Classification)
`T-Subgraph` classifies structured operational units $\mathcal{S}_m = (\mathcal{V}_m, \mathcal{E}_m)$ representing candidate attack campaigns. Stage 3 evaluates two concrete subgraph extraction modes:

1. **Mode A — $k$-Hop Host Ego-Subgraphs (`Subgraph-Ego`):** Within each window $w$ ($\Delta_{\text{host}} = 300\text{ s}$), for every active source host $v$, extract its $k$-hop neighbourhood ($k = 2$, capped at $B_{\text{sub}} = 256$ most recent incident edges to guarantee bounded memory).
2. **Mode B — Directed Causal Chain Subgraphs (`Subgraph-Chain`):** Weakly connected multi-flow components $\mathcal{C}_m$ extracted from the directed stepping-stone graph `G6`($\tau^*$) (Section 3.1), retaining all components with $|\mathcal{E}_m| \ge 2$ flows.

* **Derived Subgraph Labels:**
  * Binary campaign presence:
    $$y_{\mathcal{S}_m}^{\text{sub, bin}} = \mathbb{I}\!\left(\sum_{e \in \mathcal{E}_m} y_e^{\text{bin}} \ge 1\right) \in \{0, 1\}$$
  * Dominant campaign attack class $y_{\mathcal{S}_m}^{\text{sub, multi}} \in \mathcal{Y}_1$ (rarest-class tie-break among attack flows in $\mathcal{E}_m$) and campaign attack density $\rho_{\text{atk}}(\mathcal{S}_m) = \frac{1}{|\mathcal{E}_m|} \sum_{e \in \mathcal{E}_m} y_e^{\text{bin}}$.
* **Readout Equation (Attention-Gated + Mean/Max Pooling):**
  Given layer-$L$ flow embeddings $\mathbf{u}_e^{(L)} = \operatorname{ReLU}(\mathbf{W}_{\text{emb}} [\mathbf{h}_{u_e}^{(L)} \,\|\, \mathbf{h}_{v_e}^{(L)} \,\|\, \tilde{\mathbf{x}}_e]) \in \mathbb{R}^{h}$ (or $\mathbf{h}_e^{(L)}$ directly on `G6`), compute attention weights over member flows so a small attack sequence inside a noisy subgraph is not diluted by benign background flows:
  $$\alpha_e = \frac{\exp\!\big(\mathbf{a}^{\top} \tanh(\mathbf{W}_a \mathbf{u}_e^{(L)})\big)}{\sum_{e' \in \mathcal{E}_m} \exp\!\big(\mathbf{a}^{\top} \tanh(\mathbf{W}_a \mathbf{u}_{e'}^{(L)})\big)}$$
  $$\mathbf{h}_{\mathcal{S}_m} = \left[\sum_{e \in \mathcal{E}_m} \alpha_e \mathbf{u}_e^{(L)} \;\Bigg\|\; \max_{e \in \mathcal{E}_m} \mathbf{u}_e^{(L)}\right] \in \mathbb{R}^{2h}$$
  $$\mathbf{z}_{\mathcal{S}_m}^{\text{sub}} = \mathbf{W}_{\text{sub}, 2} \operatorname{ReLU}\!\left(\mathbf{W}_{\text{sub}, 1} \mathbf{h}_{\mathcal{S}_m}\right) \in \mathbb{R}^{|\mathcal{Y}_1|}$$
* **Data Shapes:**
  * Pooled subgraph matrix: $(M_{\text{sub}}, 256)$ (`float32`), where $M_{\text{sub}}$ is the number of extracted subgraphs/chains.
  * Logits $\mathbf{Z}^{\text{sub}}$: $(M_{\text{sub}}, |\mathcal{Y}_1|)$ (`float32`), paired with a CSR membership mapping `subgraph_to_flow_ids` so every campaign alert maps back to exact Stage 1 `flow_id` lists.
* **Cross-Task Control (`T-Flow` Induced Campaign Alert):** Compare native `T-Subgraph` against $\hat{p}_{\mathcal{S}_m}^{\text{induced}} = \max_{e \in \mathcal{E}_m} \hat{p}_e^{\text{atk}}$ from `T-Flow`.

---

## 3. Exploratory Attack-Chain Framework (Causal Proxy-Chain Extractor)

Because NetFlow v3 datasets provide flow-level labels (`y_bin`, `y_multi`) rather than explicit kill-chain IDs, Stage 3 constructs a transparent, strictly causal **Proxy-Chain Framework** and gates all chain claims on observed empirical prevalence.

### 3.1 Stepping-Stone Definition & Causal Chain Extraction Algorithm
For a chronological flow slice $\mathcal{I}$ and stepping-stone time gap $\tau \in \{30\text{ s}, 120\text{ s}, 600\text{ s}\}$, a **causal stepping-stone link** $i \to j$ exists if the destination host of flow $i$ initiates flow $j$ to a third host within $\tau$:

$$(i \to j) \in \mathcal{E}_{\text{step}}(\tau) \iff v_i = u_j \;\land\; u_i \ne v_j \;\land\; u_i \ne v_i \;\land\; u_j \ne v_j \;\land\; 0 \le t_j^{\text{start}} - t_i^{\text{start}} \le \tau$$

*(Excludes self-loops and simple 2-host request/reply ping-pong via $u_i \ne v_j$.)*

Because timestamps are non-decreasing ($i < j \implies t_i^{\text{start}} \le t_j^{\text{start}}$), the resulting graph $\mathcal{D}_{\text{step}}(\tau) = (\mathcal{I}, \mathcal{E}_{\text{step}}(\tau))$ is a **Directed Acyclic Graph (DAG)** (breaking equal-millisecond ties by `flow_id` $i < j$).

Using dynamic programming in topological (`flow_id`) order, define two exact per-flow chain attributes:
1. **Structural Chain Depth** $d_{\text{struct}}(j) \in \mathbb{Z}_{\ge 0}$: Longest directed stepping-stone path ending at flow $j$:
   $$d_{\text{struct}}(j) = \begin{cases} 0 & \text{if } \mathcal{N}_{\text{in}}^{\text{step}}(j) = \emptyset \\ 1 + \max_{i \in \mathcal{N}_{\text{in}}^{\text{step}}(j)} d_{\text{struct}}(i) & \text{otherwise} \end{cases}$$
2. **Attack-Chain Stage Depth** $d_{\text{atk}}(j) \in \mathbb{Z}_{\ge 0}$ (Evaluation-Only Ground-Truth Proxy; **never** used as an input feature):
   Restricted strictly to edges $(i \to j) \in \mathcal{E}_{\text{step}}(\tau)$ where **both** $y_i^{\text{bin}} = 1$ and $y_j^{\text{bin}} = 1$:
   * $d_{\text{atk}}(j) = 0$: Isolated attack flow or **Stage-1** (initial entry) attack flow.
   * $d_{\text{atk}}(j) \ge 1$: **Stage-2+ (Later-Stage / Stepping-Stone) Attack Flow** whose source host was itself targeted by an attack flow within $\tau$.

```text
ALGORITHM ExtractCausalChains(topo_slice, y_bin, y_multi, tau_ms, k_max=20):
    // Inputs: topo_slice sorted by t_start_ms, length E
    // Returns: step_edge_index (2, E_s), struct_depth (E,), atk_depth (E,),
    //          component_id (E,), campaign_table

    // Maintain a bounded sliding deque of incoming flows per destination host v
    incoming_by_host <- DefaultDict(Deque)
    src_list, dst_list <- [], []
    struct_depth <- Zeros(E, dtype=int32)
    atk_depth    <- Zeros(E, dtype=int32)

    FOR j IN 0..(E - 1):
        u_j, v_j, t_j <- topo_slice.src_node_id[j], topo_slice.dst_node_id[j], topo_slice.t_start_ms[j]
        IF u_j == v_j:
            CONTINUE

        // Expire stale incoming flows at host u_j older than (t_j - tau_ms)
        Q <- incoming_by_host[u_j]
        WHILE Len(Q) > 0 AND (t_j - topo_slice.t_start_ms[Q[0]]) > tau_ms:
            Q.PopLeft()

        // Connect up to k_max most recent valid stepping-stone predecessors i -> j
        linked <- 0
        FOR i IN Reversed(Q):
            u_i <- topo_slice.src_node_id[i]
            IF u_i == v_j:          // Exclude 2-host request-reply ping-pong
                CONTINUE
            src_list.Append(i); dst_list.Append(j)
            struct_depth[j] <- Max(struct_depth[j], struct_depth[i] + 1)
            IF y_bin[i] == 1 AND y_bin[j] == 1:
                atk_depth[j] <- Max(atk_depth[j], atk_depth[i] + 1)
            linked <- linked + 1
            IF linked >= k_max:
                BREAK

        // Register flow j as an incoming arrival at host v_j
        incoming_by_host[v_j].Append(j)

    step_edge_index <- Stack([src_list, dst_list], axis=0)   // Shape: (2, E_s)

    // Extract weakly connected components of size >= 2 as candidate Subgraph-Chain units
    component_id <- WeaklyConnectedComponents(num_nodes=E, edge_index=step_edge_index)
    campaign_table <- AggregateCampaignMetadata(component_id, y_bin, y_multi, atk_depth)
    RETURN step_edge_index, struct_depth, atk_depth, component_id, campaign_table
```

### 3.2 Ground-Truth Campaigns vs. Proxy Campaigns
* **Schedule-Guided Campaigns (Where Published Dataset Metadata Permits):** For `NF-CSE-CIC-IDS2018-v3` (which follows documented daily scripted attack windows) and `NF-UNSW-NB15-v3`, group attack flows sharing an active time burst ($\text{gap} \le 10\text{ min}$) and an overlapping host component into a campaign entity $\mathcal{K}_m$.
* **Proxy Chains (Fallback / Universal):** Any weakly connected component in $\mathcal{D}_{\text{step}}(\tau^*)$ containing at least one attack-to-attack stepping-stone edge ($\max_{j \in \mathcal{C}_m} d_{\text{atk}}(j) \ge 1$). Both definitions are logged explicitly as exploratory proxies.

### 3.3 Stepping-Stone Prevalence Audit & Mandatory Gating Rule
Before running chain models, compute the prevalence statistics on $\mathcal{I}_{\text{tr}} \cup \mathcal{I}_{\text{val}}$ across $\tau \in \{30\text{ s}, 120\text{ s}, 600\text{ s}\}$:

$$\rho_{\text{step}}(\tau) = \frac{\big|\{j \in \mathcal{I} \mid d_{\text{struct}}(j) \ge 1\}\big|}{|\mathcal{I}|}, \qquad \rho_{\text{atk-stage2}}(\tau) = \frac{\big|\{j \in \mathcal{I} \mid y_j^{\text{bin}} = 1 \;\land\; d_{\text{atk}}(j) \ge 1\}\big|}{\big|\{j \in \mathcal{I} \mid y_j^{\text{bin}} = 1\}\big|}$$

Also count total distinct multi-stage attack components $M_{\text{atk-chain}}(\tau)$.

* **Prevalence Gate:**
  * **`CHAIN_RICH`:** $\rho_{\text{atk-stage2}}(\tau^*) \ge 0.01$ AND $M_{\text{atk-chain}}(\tau^*) \ge 50$ on Period 1 (and verified $\ge 20$ on Period 2). Proceed with full Section 4 chain experiments and statistical CIs.
  * **`CHAIN_SPARSE`:** $0 < M_{\text{atk-chain}}(\tau^*) < 50$ or $\rho_{\text{atk-stage2}}(\tau^*) < 0.01$. Execute Section 4 strictly as a **descriptive / exploratory case study** without claiming statistical superiority on chains, and select $\tau^*$ maximising $M_{\text{atk-chain}}$ without excessive benign graph explosion.
  * **`CHAIN_ABSENT`:** $M_{\text{atk-chain}}(\tau) = 0$ for all $\tau$. Document rigorously as an empirical dataset limitation of NetFlow v3 testbeds, skip `Subgraph-Chain` training, and run `T-Subgraph` using `Subgraph-Ego` only.

---

## 4. Multi-Hop Chain-Awareness & Hidden First-Stage Evaluation

If the prevalence gate returns `CHAIN_RICH` or `CHAIN_SPARSE`, execute three targeted experiments on $\mathcal{I}_{\text{tr}} \to \mathcal{I}_{\text{val}} \to \mathcal{I}_{\text{te}}$ (5 seeds each):

### 4.1 Experiment 3A: Hop-Depth Trade-Off ($L \in \{1, 2, 3\}$)
Train `T-Flow` on $G^*$ with message-passing depths $L \in \{1, 2, 3\}$ (keeping hidden dim $h = 128$, dropout $0.2$, identical random seeds). Measure:
1. **Overall Known-Class Macro-F1** on all flows in $\mathcal{I}_{\text{te}}$.
2. **Stage-2+ Attack Recall** restricted to later-stage stepping-stone attack flows $\mathcal{I}_{\text{te}}^{\text{stage2+}} = \{j \in \mathcal{I}_{\text{te}} \mid y_j^{\text{bin}} = 1 \;\land\; d_{\text{atk}}(j) \ge 1\}$:
   $$\text{Recall}_{\text{stage2+}} = \frac{\sum_{j \in \mathcal{I}_{\text{te}}^{\text{stage2+}}} \mathbb{I}(\hat{y}_j^{\text{bin}} = 1)}{|\mathcal{I}_{\text{te}}^{\text{stage2+}}|}$$
This directly tests the over-smoothing vs. multi-hop propagation trade-off (whether $L = 3$ helps multi-stage chains while degrading overall flow F1).

### 4.2 Experiment 3B: Host Multigraph (`G1`) vs. Directed Chain Graph (`G6`) & `T-Flow` vs. `T-Subgraph`
Compare four controlled configurations on the exact same Period-2 test flows:
1. `T-Flow` on $G^*$ (with optimal depth $L^*$)
2. `T-Flow` on `G1` (if $G^* \ne \text{G1}$)
3. `T-Flow` on `G6`($\tau^*$) (directed stepping-stone flow graph)
4. `T-Subgraph` (`Subgraph-Ego` and `Subgraph-Chain`)

Evaluate three **Chain Quality Metrics**:
* **Recovered Path Purity:** Let $\hat{\mathcal{P}}$ be the set of predicted attack chains/subgraphs (or connected components formed by flows predicted positive by `T-Flow` within $\mathcal{D}_{\text{step}}(\tau^*)$). Path purity measures how free recovered chains are from benign false-positive contamination:
  $$\text{Purity}_{\text{path}} = \frac{1}{|\hat{\mathcal{P}}|} \sum_{\mathcal{C} \in \hat{\mathcal{P}}} \frac{\sum_{e \in \mathcal{C}} \mathbb{I}(y_e^{\text{bin}} = 1)}{|\mathcal{C}|}$$
* **Campaign Recall:** Fraction of true attack campaigns $\mathcal{K}_m$ (with $\ge 1$ attack flow) detected by at least one positive alert (for `T-Flow`: $\exists e \in \mathcal{K}_m, \hat{y}_e^{\text{bin}} = 1$; for `T-Subgraph`: $\hat{y}_{\mathcal{K}_m}^{\text{sub, bin}} = 1$):
  $$\text{Recall}_{\text{camp}} = \frac{1}{|\mathcal{K}_{\text{atk}}|} \sum_{\mathcal{K}_m \in \mathcal{K}_{\text{atk}}} \mathbb{I}\big(\text{Detected}(\mathcal{K}_m)\big)$$
* **Campaign-Level Precision & False-Alarm Compression:** Ratio of false-positive alerts per $10{,}000$ benign flows ($\text{FPA}_{10\text{k}}$) across `T-Flow`, `T-Host`, and `T-Subgraph`.

### 4.3 Experiment 3C: Hidden First-Stage (Second-Stage Detection) Stress Test
A critical question for multi-hop GNNs is whether they detect **Stage-2 lateral movement** even when Stage-1 (initial entry) is stealthy or unflagged. Evaluate two controlled perturbations at **inference time** on $\mathcal{I}_{\text{te}}$ (using already-trained Period-1 models—no retraining required):

1. **Missed-Stage-1 Conditioning (Natural Stealth):** Restrict evaluation strictly to Stage-2+ flows $j \in \mathcal{I}_{\text{te}}^{\text{stage2+}}$ whose direct Stage-1 predecessor $i$ was **missed** by the standalone tabular `XGBoost` baseline from Stage 2 ($\hat{y}_{i, \text{XGB}}^{\text{bin}} = 0$). Compare $\text{Recall}_{\text{stage2+} \mid \text{S1-missed}}$ across `XGBoost`, `G1` ($L=1,2,3$), `G6`($\tau^*$), and `T-Subgraph`.
2. **Stage-1 Feature Masking (Controlled Ablation):** For every Stage-1 predecessor $i$ of a Stage-2+ flow $j \in \mathcal{I}_{\text{te}}^{\text{stage2+}}$, replace flow $i$'s feature vector with the Period-1 **Benign median vector** $\boldsymbol{\mu}_{\text{benign}}^{(1)}$ (leaving the graph edge $(i \to j)$ intact):
   $$\tilde{\mathbf{x}}_i^{\text{masked}} = (1 - \alpha) \tilde{\mathbf{x}}_i + \alpha \boldsymbol{\mu}_{\text{benign}}^{(1)}, \quad \alpha \in \{0.0, 0.5, 1.0\}$$
   Measure the Stage-2+ recall retention ratio:
   $$R_{\text{retain}}(\alpha) = \frac{\text{Recall}_{\text{stage2+}}(\alpha)}{\text{Recall}_{\text{stage2+}}(0.0) + 10^{-8}}$$
   *Interpretation:* If `G6` or $L \ge 2$ retains high Stage-2 recall at $\alpha = 1.0$, detection relies on structural topology + Stage-2 features; if recall drops sharply as $\alpha \to 1.0$, the GNN was genuinely propagating Stage-1 malicious context across hops to catch Stage-2!

---

## 5. Multi-Criteria Task Selection, Explainer Compatibility & Freeze Rule

Stage 3 freezes the operational task formulation for Stages 4–7 by evaluating all three tasks across **six explicit criteria**:

| Criterion | Metric / Check | Why It Matters for Stages 4–7 |
| :--- | :--- | :--- |
| **1. Chronological Reliability** | Known-Class Macro-F1 & Binary AUPRC on $\mathcal{I}_{\text{te}}$ (5 seeds + paired bootstrap CI) | Core detection accuracy under temporal shift |
| **2. Label Availability & Cost** | Native labels vs. derived labels; compatibility with Stage 4's $5\% / 20\%$ flow-level SOC label budget | Derived host/subgraph labels require annotating *multiple* member flows per unit—explicitly quantify effective label multiplication factor |
| **3. Class Balance & Calibration** | Effective minority-class prevalence & FPR at $95\%$ recall | Prevents catastrophic collapse in continual class-incremental scenario `S2` |
| **4. Operational Actionability** | Alert granularity, $\text{FPA}_{10\text{k}}$, and Campaign Recall | Measures real SOC analyst triage burden |
| **5. Compute Cost** | Training sec/epoch, inference ms per $10\text{k}$ flows, peak GPU VRAM | Must remain tractable across $K = 10$ periods $\times$ 5 policies $\times$ 10 CL methods in Stage 5 |
| **6. Stage 6 Explainer Compatibility** | Deterministic anchor stability across graph updates $t \to t+1$, IG feature-gradient differentiability, GNNExplainer mask support | **Hard Prerequisite for Stage 6:** Must cleanly support the $2 \times 2$ Weight-vs-Policy drift decomposition on fixed anchors |

### 5.1 Explainer-Compatibility Gate (Connecting Stage 3 to Stage 6)
Before freezing a task, run a single-step dry-run verification on Period-1 validation samples:
* Confirm autograd produces finite, non-zero input gradients $\nabla_{\tilde{\mathbf{x}}} z_y$ (Integrated Gradients readiness).
* Confirm target prediction anchors remain uniquely addressable across changing graphs $G_t \to G_{t+1}$ (`flow_id` for `T-Flow`; `(host_id, window_id)` for `T-Host`; `subgraph_anchor_id` for `T-Subgraph`).

### 5.2 Formal Stage 3 Freeze Decision Rule
1. **Primary Task Freeze (`primary_task`):**
   * Select `T-Flow` as the primary continual-learning task for Stages 4–7 **unless** `T-Host` or `T-Subgraph` beats `T-Flow` on *both* its native task metric and Flow-Induced equivalent by a $95\%$ bootstrap CI clear of zero **and** passes the Stage 6 Explainer-Compatibility Gate without exceeding $2\times$ the compute/label budget.
   * Freeze the optimal hop depth $L^* \in \{1, 2, 3\}$ that maximises Period-1 validation Macro-F1 (preferring $L = 2$ if within $0.005$ of $L = 3$ for lower VRAM and faster continual updates in Stage 5).
2. **Operational Deployment Recommendation (`deployment_mode`):**
   * **`SINGLE_LEVEL_FLOW`:** `T-Flow` dominates both per-flow detection and induced host/campaign aggregation.
   * **`TWO_LEVEL_FLOW_PLUS_CAMPAIGN`:** `T-Flow` is most reliable overall (frozen as primary for Stages 4–7), **and** `T-Subgraph` (or `T-Host`) achieves a statistically significant improvement ($\text{CI}_{\text{lo}} > 0$) on Campaign Recall or Stage-2+ Hidden-First-Stage Recall. Reported as a dual-tier SOC architecture recommendation (Flow Alert + Campaign/Host Triage).

---

## 6. End-to-End Pseudocode (Stage 3)

```text
ALGORITHM Stage3_ActionableTasksAndChains(dataset_id, seeds=[42, 43, 44, 45, 46]):

    // ---------------------------------------------------------
    // 3.0 Load Immutable Stage 1 & Stage 2 Artifacts (K=5)
    // ---------------------------------------------------------
    topo, labels, X_raw, X_scaled, prep <- LoadStage1Artifacts(dataset_id, K=5)
    recipe                              <- LoadStage2Recipe(dataset_id)

    idx_tr  <- Where(labels.period_K5 == 1 AND labels.split_K5 == 0)
    idx_val <- Where(labels.period_K5 == 1 AND labels.split_K5 == 1)
    idx_te  <- Where(labels.period_K5 == 2)

    Y1_classes      <- Unique(labels.y_multi[idx_tr])
    eval_mask_multi <- IsIn(labels.y_multi[idx_te], Y1_classes)
    mu_benign_1     <- Median(X_scaled[idx_tr][labels.y_bin[idx_tr] == 0], axis=0)

    // ---------------------------------------------------------
    // 3.1 Stepping-Stone Prevalence Audit (Strictly on Period 1)
    // ---------------------------------------------------------
    prevalence_audit <- {}
    idx_p1 <- idx_tr U idx_val
    FOR tau_sec IN [30, 120, 600]:
        edges_s, d_str, d_atk, comp_id, camp_tbl <- ExtractCausalChains(
            topo[idx_p1], labels.y_bin[idx_p1], labels.y_multi[idx_p1], tau_ms=tau_sec*1000
        )
        prevalence_audit[tau_sec] <- ComputePrevalenceStats(d_str, d_atk, camp_tbl)

    tau_star, chain_gate <- ApplyPrevalenceGate(prevalence_audit)
    // chain_gate in {"CHAIN_RICH", "CHAIN_SPARSE", "CHAIN_ABSENT"}

    // Extract Period-2 test chains (for evaluation only; never tuned on)
    edges_te_s, d_str_te, d_atk_te, comp_te, camp_te <- ExtractCausalChains(
        topo[idx_te], labels.y_bin[idx_te], labels.y_multi[idx_te], tau_ms=tau_star*1000
    )

    // ---------------------------------------------------------
    // 3.2 Task 1 (T-Flow) & Hop-Depth Sweep (L in {1, 2, 3})
    // ---------------------------------------------------------
    G_tr  <- build_graph(topo[idx_tr],  X_raw[idx_tr],  X_scaled[idx_tr],  prep.masks[recipe.F], recipe)
    G_val <- build_graph(topo[idx_p1],  X_raw[idx_p1],  X_scaled[idx_p1],  prep.masks[recipe.F], recipe)
    G_te  <- build_graph(topo[idx_te],  X_raw[idx_te],  X_scaled[idx_te],  prep.masks[recipe.F], recipe)

    flow_results <- {}
    FOR L IN [1, 2, 3]:
        ckpts, probs_te, cost <- TrainEvalTask("T-Flow", G_tr, G_val, G_te, idx_val, Y1_classes, L=L, seeds=seeds)
        metrics <- EvaluateFlowAndStage2Metrics(probs_te, labels[idx_te], eval_mask_multi, d_atk_te, camp_te)
        flow_results[L] <- {ckpts, probs_te, metrics, cost}
        AppendTestEvalLog(dataset_id, "Stage3_TFlow", L, metrics)

    L_star <- SelectOptimalHopDepthOnVal(flow_results, prefer_L2_margin=0.005)
    best_flow_probs <- flow_results[L_star].probs_te

    // ---------------------------------------------------------
    // 3.3 Task 2 (T-Host): Windowed Host Triage vs. Induced T-Flow
    // ---------------------------------------------------------
    delta_host <- recipe.graph_params.delta_sec IF recipe.graph_id == "G4" ELSE 300
    H_tr  <- BuildWindowedHostTaskGraph(topo[idx_tr],  X_raw[idx_tr],  X_scaled[idx_tr],  labels[idx_tr],  recipe, delta_host)
    H_val <- BuildWindowedHostTaskGraph(topo[idx_val], X_raw[idx_val], X_scaled[idx_val], labels[idx_val], recipe, delta_host)
    H_te  <- BuildWindowedHostTaskGraph(topo[idx_te],  X_raw[idx_te],  X_scaled[idx_te],  labels[idx_te],  recipe, delta_host)

    host_ckpts, host_probs_te, host_cost <- TrainEvalTask("T-Host", H_tr, H_val, H_te, Y1_classes, L=L_star, seeds=seeds)
    host_metrics        <- EvaluateHostMetrics(host_probs_te, H_te.host_labels)
    induced_host_probs  <- AggregateFlowProbsToHosts(best_flow_probs, topo[idx_te], H_te.window_ids, mode=["max", "noisy_or"])
    induced_host_metrics <- EvaluateHostMetrics(induced_host_probs, H_te.host_labels)
    ci_host_vs_induced  <- PairedBootstrapCI(host_probs_te, induced_host_probs["max"], B=1000)
    AppendTestEvalLog(dataset_id, "Stage3_THost", delta_host, {host_metrics, induced_host_metrics})

    // ---------------------------------------------------------
    // 3.4 Task 3 (T-Subgraph): Ego & Chain Subgraphs vs. Induced T-Flow
    // ---------------------------------------------------------
    subgraph_results <- {}
    sub_modes <- ["Subgraph-Ego"] + (["Subgraph-Chain"] IF chain_gate != "CHAIN_ABSENT" ELSE [])
    FOR mode IN sub_modes:
        S_tr  <- BuildSubgraphDataset(mode, topo[idx_tr],  X_raw[idx_tr],  X_scaled[idx_tr],  labels[idx_tr],  recipe, tau_star)
        S_val <- BuildSubgraphDataset(mode, topo[idx_val], X_raw[idx_val], X_scaled[idx_val], labels[idx_val], recipe, tau_star)
        S_te  <- BuildSubgraphDataset(mode, topo[idx_te],  X_raw[idx_te],  X_scaled[idx_te],  labels[idx_te],  recipe, tau_star)

        s_ckpts, s_probs_te, s_cost <- TrainEvalTask("T-Subgraph", S_tr, S_val, S_te, Y1_classes, L=L_star, seeds=seeds)
        s_metrics        <- EvaluateSubgraphMetrics(s_probs_te, S_te.sub_labels, S_te.flow_membership)
        induced_s_probs  <- AggregateFlowProbsToSubgraphs(best_flow_probs, S_te.flow_membership, mode="max")
        ci_sub_vs_ind    <- PairedBootstrapCI(s_probs_te, induced_s_probs, B=1000)
        subgraph_results[mode] <- {s_ckpts, s_probs_te, s_metrics, ci_sub_vs_ind, s_cost}
        AppendTestEvalLog(dataset_id, "Stage3_TSubgraph", mode, s_metrics)

    // ---------------------------------------------------------
    // 3.5 Exploratory Chain-Awareness & Hidden First-Stage Tests
    // ---------------------------------------------------------
    chain_eval <- {}
    IF chain_gate != "CHAIN_ABSENT":
        // Compare G1 vs G6(tau*) on Stage-2+ flows
        G6_recipe <- OverrideRecipeToG6(recipe, tau_sec=tau_star)
        G6_tr  <- build_graph(topo[idx_tr], X_raw[idx_tr], X_scaled[idx_tr], prep.masks[recipe.F], G6_recipe)
        G6_val <- build_graph(topo[idx_p1], X_raw[idx_p1], X_scaled[idx_p1], prep.masks[recipe.F], G6_recipe)
        G6_te  <- build_graph(topo[idx_te], X_raw[idx_te], X_scaled[idx_te], prep.masks[recipe.F], G6_recipe)
        g6_ckpts, g6_probs_te, _ <- TrainEvalTask("T-Flow", G6_tr, G6_val, G6_te, idx_val, Y1_classes, L=L_star, seeds=seeds)

        // Experiment 3C.1: Stage-2+ Recall conditioned on Stage-1 missed by Stage-2 XGBoost
        xgb_p2_preds <- LoadStage2BaselinePreds(dataset_id, model="XGB", F=recipe.F)
        s1_missed_mask <- IdentifyStage2FlowsWithMissedStage1(edges_te_s, d_atk_te, xgb_p2_preds)

        // Experiment 3C.2: Stage-1 Feature Occlusion (alpha in {0.0, 0.5, 1.0})
        occlusion_scores <- {}
        FOR alpha IN [0.0, 0.5, 1.0]:
            X_te_occ <- MaskStage1PredecessorFeatures(X_scaled[idx_te], edges_te_s, d_atk_te, mu_benign_1, alpha)
            occlusion_scores[alpha]["G_star"] <- EvalStage2RecallWithFeatures(flow_results[L_star].ckpts, topo[idx_te], X_te_occ, recipe)
            occlusion_scores[alpha]["G6"]     <- EvalStage2RecallWithFeatures(g6_ckpts, topo[idx_te], X_te_occ, G6_recipe)

        chain_eval <- CompileChainQualityReport(flow_results, g6_probs_te, subgraph_results,
                                                s1_missed_mask, occlusion_scores, camp_te)

    // ---------------------------------------------------------
    // 3.6 Explainer-Compatibility Dry Run, Freeze Rule & Exit Gate
    // ---------------------------------------------------------
    xai_compat <- RunExplainerCompatibilityDryRun({T-Flow, T-Host, T-Subgraph}, G_val, H_val, S_val)
    task_freeze <- ApplyStage3FreezeDecisionRule(flow_results, host_metrics, subgraph_results,
                                                 chain_eval, xai_compat, L_star, chain_gate)

    SaveJSON(dataset_id, "frozen_stage3_task.json", task_freeze)
    SaveJSON(dataset_id, "task_comparison_results.json", {flow_results, host_metrics, subgraph_results, xai_compat})
    SaveJSON(dataset_id, "chain_prevalence_report.json", {prevalence_audit, chain_gate, chain_eval})
    SaveParquet(dataset_id, "proxy_chains_P2.parquet", camp_te)
    RunStage3ExitGateAssertions(dataset_id)
    RETURN task_freeze
```

---

## 7. Output Artifact Contract (Interface to Stages 4–7)

Every dataset writes an immutable directory under `artifacts/stage3/{dataset_id}/`. Stages 4–7 consume `frozen_stage3_task.json` directly alongside Stage 1 and Stage 2 artifacts.

```text
artifacts/stage3/{dataset_id}/
├── frozen_stage3_task.json        # Frozen primary task, L*, deployment_mode, explainer readiness
├── task_comparison_results.json   # Full T-Flow, T-Host, T-Subgraph & induced-aggregation metrics + CIs
├── chain_prevalence_report.json   # Stepping-stone prevalence (tau=30,120,600s), chain gate & Exp 3A-3C
├── proxy_chains_P2.parquet        # Period-2 extracted chains (flow_id, component_id, struct_depth, atk_depth)
└── test_eval_log.jsonl            # Append-only audit log of every Period-2 test evaluation in Stage 3
```

### 7.1 Canonical `frozen_stage3_task.json` Schema
```json
{
  "dataset_id": "unsw_v3",
  "primary_task": "T-Flow | T-Host | T-Subgraph",
  "deployment_mode": "SINGLE_LEVEL_FLOW | TWO_LEVEL_FLOW_PLUS_CAMPAIGN",
  "optimal_hop_depth": 2,
  "triage_window_sec": 300,
  "chain_gate": "CHAIN_RICH | CHAIN_SPARSE | CHAIN_ABSENT",
  "optimal_chain_tau_sec": 120,
  "anchor_unit": "flow_id | host_window_id | subgraph_id",
  "xai_ig_grad_verified": true,
  "xai_gnnexplainer_verified": true,
  "metrics_summary_P2": {
    "t_flow_macro_f1": 0.0,
    "t_host_macro_f1": 0.0,
    "t_host_induced_macro_f1": 0.0,
    "t_subgraph_campaign_recall": 0.0,
    "stage2_recall_L_star": 0.0
  }
}
```

### 7.2 Reusable Library Contracts (Shared with Stages 4–7)
Stage 3 exposes two stateless, tested Python interfaces so Stages 4–7 never re-implement task target derivation or readout heads:

1. **Task Target Builder:**
   ```text
   build_task_targets(
       graph_obj: PyG Data | HeteroData,
       topo_slice: DataFrame,
       labels_slice: DataFrame,
       task_config: dict        // frozen_stage3_task.json
   ) -> dict{"y_bin": Tensor, "y_multi": Tensor, "unit_ids": Tensor}
   ```
2. **Modular Readout Head Factory:**
   ```text
   build_task_head(
       task_name: str,          // "T-Flow" | "T-Host" | "T-Subgraph"
       in_dim: int,
       num_classes: int,
       expandable_head: bool = True   // Supports Class-Incremental S2 head expansion in Stage 5!
   ) -> nn.Module
   ```
   *(Setting `expandable_head=True` ensures the final linear classifier layer supports adding new output neurons cleanly when emerging attack classes arrive in Stage 5 Scenario `S2`.)*

---

## 8. Automated Exit Gate (Verification Checklist Before Stage 4)

Stage 3 is marked **COMPLETE** only when all 8 automated assertions pass:

1. **Strict Quarantine Integrity:** Assert `test_eval_log.jsonl` and all Period-1/2 artifacts contain **zero** reads or evaluations on `period_K5` $\in \{3, 4, 5\}$.
2. **Causal DAG Verification:** Assert every stepping-stone edge $(i \to j)$ returned by `ExtractCausalChains` satisfies `t_start_ms[i] <= t_start_ms[j]`, `flow_id[i] < flow_id[j]`, `dst_node_id[i] == src_node_id[j]`, `src_node_id[i] != dst_node_id[j]`, and `t_start_ms[j] - t_start_ms[i] <= tau_ms`.
3. **Zero Label Leakage in Chain Extraction:** Assert `struct_depth` and `component_id` are bit-for-bit identical when `y_bin` is replaced with all-zeros (confirming graph topology never peeks at ground-truth labels).
4. **Window Isolation for `T-Host`:** Assert zero edges in `H_tr`, `H_val`, or `H_te` connect flows from different $\Delta_{\text{host}}$ windows.
5. **Subgraph Membership Alignment:** Assert every flow index in `S_te.flow_membership` maps back to a valid `flow_id` in $\mathcal{I}_{\text{te}}$, with no cross-split leakage from $\mathcal{I}_{\text{tr}}$ or $\mathcal{I}_{\text{val}}$.
6. **Explainer Readiness Verified:** Assert `xai_ig_grad_verified == true` and `xai_gnnexplainer_verified == true` for the frozen `primary_task` (finite, non-zero input gradients on a batch of 32 Period-1 validation anchors).
7. **Expandable Head Verification:** Unit-test `build_task_head(..., expandable_head=True)` by expanding output classes from $C_1$ to $C_1 + 2$ and asserting existing class logits remain bit-for-bit unchanged before training.
8. **Schema & Gate Completeness:** Assert `frozen_stage3_task.json` validates against Section 7.1, explicitly recording `primary_task`, `optimal_hop_depth`, `deployment_mode`, and `chain_gate`.
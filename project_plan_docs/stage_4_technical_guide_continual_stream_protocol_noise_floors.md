# Stage 4 Technical Guide: Continual Stream Protocol & Noise Floors

**Project:** Updating Graph-Based Intrusion Detectors Under Drift on NetFlow v3  
**Document:** Stage 4 of 7 | **Status:** Pre-Implementation Specification (v1.0)  
**Inputs:** Immutable Stage 1 (`artifacts/stage1/{dataset_id}/`), Stage 2 (`artifacts/stage2/{dataset_id}/`), and Stage 3 (`artifacts/stage3/{dataset_id}/`) artifacts  
**Outputs:** Frozen chronological scenario streams (`S1`–`S3`), SOC label-budget masks ($5\%, 20\%, 100\%$), reusable `U1`–`U5` graph-update policy engine, frozen Period-1 GNN hyper-parameters, fixed Attack/Benign anchor sets, and calibrated **Continuation-Null & Seed-Null Noise Floors** consumed by Stages 5–7.

---

## 1. Stage 4 Objectives, Consumed Contract & Zero-Leakage Boundary

Stage 4 is the **protocol and calibration backbone** connecting static Stages 1–3 to continual and explainability Stages 5–7. It freezes *every* operational constraint and statistical baseline before a single continual learning algorithm touches Periods $2 \dots K$:

1. **Deterministic Chronological Streams (`S1`, `S2`, `S3`):** Converts Stage 1's chronological periods ($K \in \{5, 10\}$) into reproducible traffic-drift, class-incremental, and recurring-attack streams without ever shuffling across time.
2. **Realistic Operational Budgets:** Defines exact mechanics for **test-then-train** evaluation, **label delay** ($d \in \{0, 1\}$ period), **SOC label budgets** ($b \in \{100\%, 20\%, 5\%\}$), and **replay memory budgets** ($B \in \{0, 1\text{k}, 5\text{k}, 20\text{k}\}$).
3. **Graph-Update Policy State Engine (`U1`–`U5`):** Implements one canonical graph state-transition engine shared by Stage 5 (training) and Stage 6 ($2 \times 2$ weight-vs-policy drift decomposition).
4. **Period-1 Hyper-Parameter Freezing:** Tunes all Stage 5 GNN architectures (`E-GraphSAGE`, `E-GAT`, `GINE`, optional `HeteroSAGE`/`TGN`) strictly on Period 1 Train/Val so hyper-parameters are frozen across all later periods.
5. **Fixed Anchor Sets & Calibrated Noise Floors:** Locks immutable **Attack** and **Benign** anchor sets and computes 10-seed **Continuation-Null** and **Seed-Null** drift ceilings strictly on Period 1.

> **Scope Note on Custom Algorithms:** Custom continual algorithms (`C1`–`C4`) are **not** trained here (they are gated and evaluated in Stage 7). However, Stage 4 specifies three reusable protocol algorithms upfront (Sections 2, 3, and 5) before the end-to-end execution pseudocode (Section 7): the **Chronological Scenario Generator**, the **Graph-Update Policy Engine (`U1`–`U5`)**, and the **10-Seed Noise-Floor Calibrator**.

### 1.1 Consumed Artifacts (Read-Only from Stages 1–3)

| Source | Artifact | Shape / Type | Stage 4 Usage |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `topology.parquet` | $(N, 10)$, `int64`/`int32` | Stream-consistent and period-local node IDs, timestamps for `U1`–`U5` graph snapshots |
| **Stage 1** | `labels_and_periods.parquet` | $(N, 7)$, `int64`/`int16`/`int8` | Targets (`y_bin`, `y_multi`) and period/split masks for both $K = 5$ and $K = 10$ |
| **Stage 1** | `X_scaled_K5.npy`, `X_raw_imputed_K5.npy` & `*_K10.npy` | $(N, d_{\text{F1}})$, `float32` | Frozen-scaled flow features and raw-imputed features for both cadences |
| **Stage 1** | `preprocessor_K5.json`, `preprocessor_K10.json`, `audit_report.json` | JSON | Feature masks (`m_F1`, `m_F2`, `m_F6`, `m_temp`), Period-1 priors $\boldsymbol{\pi}^{(1)}$, and per-period class-count matrix $\mathbf{M}_K \in \mathbb{Z}_{\ge 0}^{K \times C}$ |
| **Stage 2** | `frozen_stage2_recipe.json` & `build_graph()` | JSON / Function | Frozen graph type $G^*$, parameters, feature mask $F^*$, node feature config $N^*$, loss type, and $K=5$ node scaler |
| **Stage 3** | `frozen_stage3_task.json`, `build_task_targets()`, `build_task_head()` | JSON / Functions | Frozen `primary_task`, hop depth $L^*$, `anchor_unit`, and expandable multi-class readout head |

### 1.2 Cadence-Specific Node Scaler Hygiene ($K = 10$ Safeguard)
Stage 2 fitted `frozen_node_scaler` strictly on `period_K5 == 1 & split_K5 == 0`. Because Period 1 under $K = 10$ is half as long as Period 1 under $K = 5$, reusing the $K = 5$ node scaler for $K = 10$ would leak Period 2 of $K = 10$. Therefore, Step 4.0 fits an independent `frozen_node_scaler_K10` strictly on `period_K10 == 1 & split_K10 == 0` using Stage 2's exact $N^*$ formula, storing both scalers in `protocol_config.json`.

---

## 2. Protocol Algorithm 1: Chronological Scenario Stream Generator (`S1`–`S3`)

Let $\mathbf{M}_K \in \mathbb{Z}_{\ge 0}^{K \times C}$ be Stage 1's per-period class count matrix for cadence $K \in \{5, 10\}$, where $c = 0$ is `Benign` and $\mathcal{Y}_{\text{atk}} = \{1, \dots, C - 1\}$ are the attack classes. All three scenarios operate strictly by **boolean flow masking** on Stage 1's sorted stream—timestamps remain monotonically non-decreasing ($t_i^{\text{start}} \le t_j^{\text{start}}$ for $i < j$) and zero rows are ever reordered.

### 2.1 Scenario `S1`: Traffic Drift (Fixed Known Class Set)
Isolates pure covariate and concept drift in benign and attack traffic without class-head expansion.
* **Persistent Class Selection:** Let $n_{\min} = 20$ be the minimum flows per period for reliable per-class evaluation. Define:
  $$\mathcal{Y}_{\text{S1}} = \{0\} \cup \left\{c \in \mathcal{Y}_{\text{atk}} \;\middle|\; M_K[1, c] \ge n_{\min} \;\land\; \frac{1}{K} \sum_{p=1}^{K} \mathbb{I}\!\left(M_K[p, c] \ge n_{\min}\right) \ge 0.80\right\}$$
  *(If $|\mathcal{Y}_{\text{S1}} \setminus \{0\}| < 2$ on a scripted dataset such as `CIC-IDS2018-v3` where attacks occur on disjoint days, lower the persistence threshold to $\ge 0.50$, and if still $< 2$, automatically log `S1_BINARY_ONLY` where `S1` evaluates binary Benign-vs-Attack traffic drift on all flows.)*
* **Stream Mask:** $m_i^{\text{S1}} = \mathbb{I}\!\left(y_i^{\text{multi}} \in \mathcal{Y}_{\text{S1}}\right) \in \{0, 1\}^{N}$.
* **Active Head Size:** Constant $|\mathcal{Y}_{\text{S1}}|$ across all periods $p \in \{1, \dots, K\}$.

### 2.2 Scenario `S2`: Emerging Attacks (Class-Incremental Learning)
Models zero-day attack categories arriving over time, requiring Stage 3's `expandable_head` to grow output neurons.
* **Chronological Wave Assignment:** For each attack class $c \in \mathcal{Y}_{\text{atk}}$, determine its natural first substantial appearance period:
  $$p_{\text{first}}(c) = \min\left\{p \in \{1, \dots, K\} \;\middle|\; M_K[p, c] \ge n_{\min}\right\}$$
  * **Case A (Naturally Staggered — e.g., `CIC-IDS2018-v3`):** If at least 2 distinct waves exist naturally after Period 1 ($\max_c p_{\text{first}}(c) \ge 2$ and $|\{c \mid p_{\text{first}}(c) = 1\}| \ge 2$), use the dataset's exact natural arrival wave $w(c) = p_{\text{first}}(c)$.
  * **Case B (All Classes Present in Period 1 — e.g., `UNSW-NB15-v3`):** To construct a controlled class-incremental schedule without reordering time, deterministically sort $\mathcal{Y}_{\text{atk}}$ by total Period-1 prevalence (descending) and partition into $W = \min(4, K - 1)$ waves:
    * Base wave $\mathcal{W}_1$: top $\max(2, \lfloor |\mathcal{Y}_{\text{atk}}| / 2 \rfloor)$ attack classes arrive in Period $p = 1$.
    * Emerging waves $\mathcal{W}_2, \dots, \mathcal{W}_W$: remaining attack classes are distributed round-robin across scheduled arrival periods $p \in \{2, \dots, K - 1\}$ so every emerging class has at least one subsequent period to measure retention and forgetting.
* **Cumulative Active Class Set at Period $p$:**
  $$\mathcal{Y}_{\text{S2}}^{(p)} = \{0\} \cup \bigcup_{q \le p} \mathcal{W}_q, \qquad \Delta \mathcal{Y}_{\text{S2}}^{(p)} = \mathcal{Y}_{\text{S2}}^{(p)} \setminus \mathcal{Y}_{\text{S2}}^{(p-1)}$$
* **Stream Mask (Zero Future-Class Peek):** For flow $i$ in period $p = p_K(i)$:
  $$m_i^{\text{S2}} = \mathbb{I}\!\left(y_i^{\text{multi}} \in \mathcal{Y}_{\text{S2}}^{(p)}\right) \in \{0, 1\}^{N}$$
  Flows from not-yet-emerged classes are masked out until their wave arrives; once a class emerges in period $p$, all of its flows in periods $p, \dots, K$ remain active.

### 2.3 Scenario `S3`: Recurring Attacks (Disappearance & Return)
Tests long-horizon attack stability when a known attack vanishes for multiple periods and later resurfaces.
* **Recurring Class Set ($\mathcal{Y}_{\text{rec}}$):** Select attack classes present in Period 1 ($M_K[1, c] \ge n_{\min}$) and in late return periods $p \in \mathcal{P}_{\text{ret}} = \{\lceil 0.7 K \rceil, \dots, K\}$. Choose up to $\max(2, \lfloor |\mathcal{Y}_{\text{elig}}| / 2 \rfloor)$ such classes (prioritising rare/medium classes where forgetting is most severe).
* **Controlled Blackout Window ($\mathcal{P}_{\text{gap}}$):**
  $$\mathcal{P}_{\text{gap}} = \begin{cases} \{3\} & \text{if } K = 5 \\ \{4, 5, 6\} & \text{if } K = 10 \end{cases}$$
* **Asymmetric Train/Test Masking:**
  * During blackout periods $p \in \mathcal{P}_{\text{gap}}$, flows with $y_i^{\text{multi}} \in \mathcal{Y}_{\text{rec}}$ are masked out ($m_i^{\text{S3}} = 0$) so the model receives **zero new training examples** of $\mathcal{Y}_{\text{rec}}$ during the gap while continuing to update on benign traffic and other attacks.
  * During return periods $p \in \mathcal{P}_{\text{ret}}$, all $\mathcal{Y}_{\text{rec}}$ flows reappear ($m_i^{\text{S3}} = 1$), enabling direct measurement of **Zero-Shot Return Recall** (before updating on the return period) and **Recovery Speed**.

```text
ALGORITHM BuildScenarioStreams(labels_df, M_K, K, n_min=20):
    // Inputs: labels_df (N, 7), per-period class counts M_K (K, C), cadence K
    // Returns: stream_masks (dict S -> bool[N]), schedules (dict S -> per-period class metadata)

    N <- Len(labels_df)
    p_vec <- labels_df[f"period_K{K}"].to_numpy()
    y_vec <- labels_df["y_multi"].to_numpy()

    // --- S1: Traffic Drift ---
    Y_S1, s1_mode <- SelectPersistentClasses(M_K, n_min=n_min, min_frac=0.80)
    mask_S1 <- IsIn(y_vec, Y_S1) IF s1_mode == "MULTI" ELSE Ones(N, dtype=bool)
    sched_S1 <- {p: {"active": Y_S1, "new": [], "absent": []} FOR p IN 1..K}

    // --- S2: Emerging Attacks (Class-Incremental) ---
    waves_S2 <- ConstructChronologicalWaves(M_K, K, n_min=n_min)
    mask_S2  <- Zeros(N, dtype=bool)
    sched_S2 <- {}
    cum_classes <- {0}
    FOR p IN 1..K:
        new_c <- waves_S2[p]
        cum_classes <- cum_classes U new_c
        idx_p <- Where(p_vec == p)
        mask_S2[idx_p] <- IsIn(y_vec[idx_p], cum_classes)
        sched_S2[p] <- {"active": Sort(cum_classes), "new": Sort(new_c), "absent": []}

    // --- S3: Recurring Attacks ---
    P_gap <- [3] IF K == 5 ELSE [4, 5, 6]
    P_ret <- Range(Ceil(0.7 * K), K + 1)
    Y_rec, Y_all_p1 <- SelectRecurringClasses(M_K, P_ret, n_min=n_min)
    mask_S3  <- IsIn(y_vec, Y_all_p1)
    sched_S3 <- {}
    FOR p IN 1..K:
        IF p IN P_gap:
            idx_gap_rec <- Where((p_vec == p) AND IsIn(y_vec, Y_rec))
            mask_S3[idx_gap_rec] <- False
            sched_S3[p] <- {"active": Sort(Y_all_p1 \ Y_rec), "new": [], "absent": Sort(Y_rec)}
        ELSE:
            sched_S3[p] <- {"active": Sort(Y_all_p1), "new": [], "absent": []}

    RETURN {"S1": mask_S1, "S2": mask_S2, "S3": mask_S3}, {"S1": sched_S1, "S2": sched_S2, "S3": sched_S3}
```

---

## 3. Operational Protocol: Test-Then-Train, Label Delay & SOC Label Budgets

For any scenario $S \in \{\text{S1}, \text{S2}, \text{S3}\}$, cadence $K \in \{5, 10\}$, and period $p \in \{1, \dots, K\}$, let the scenario-filtered indices be:

$$\mathcal{I}_p(S) = \left\{i \in \{0, \dots, N-1\} \;\middle|\; p_K(i) = p \;\land\; m_i^{S} = 1\right\}$$

$$\mathcal{I}_p^{\text{train}}(S) = \left\{i \in \mathcal{I}_p(S) \;\middle|\; s_K(i) = 0\right\}, \qquad \mathcal{I}_p^{\text{val}}(S) = \left\{i \in \mathcal{I}_p(S) \;\middle|\; s_K(i) = 1\right\}$$

### 3.1 Exact Test-Then-Train Timeline with Label Delay ($d \in \{0, 1\}$)

| Step | Period $p = 1$ (Initial Deployment) | Period $p \in \{2, \dots, K\}$ with Delay $d = 0$ | Period $p \in \{2, \dots, K\}$ with Delay $d = 1$ |
| :--- | :--- | :--- | :--- |
| **1. Test (Evaluate)** | None (initial training period) | Score **unseen** $\mathcal{I}_p(S)$ with $f_{p-1}$ on graph $\mathcal{G}_p^{\text{eval}}$ | Score **unseen** $\mathcal{I}_p(S)$ with $f_{p-1}$ on graph $\mathcal{G}_p^{\text{eval}}$ |
| **2. Label Arrival** | $100\%$ of $\mathcal{I}_1^{\text{train}}(S)$ labelled | Budgeted subset $\mathcal{L}_p(b) \subseteq \mathcal{I}_p^{\text{train}}(S)$ arrives | Budgeted subset $\mathcal{L}_{p-1}(b) \subseteq \mathcal{I}_{p-1}^{\text{train}}(S)$ arrives *(for $p = 2$, Period 1 is already trained $\implies$ no weight update at $p = 2$, so $f_2 = f_1$)* |
| **3. Update (Train)** | Train $f_1$ on $\mathcal{I}_1^{\text{train}}(S)$; early-stop on $\mathcal{I}_1^{\text{val}}(S)$ | Update $f_{p-1} \to f_p$ using $\mathcal{L}_p(b)$ (+ replay buffer $\mathcal{B}_{p-1}$); validate on $\mathcal{I}_p^{\text{val}}(S)$ | Update $f_{p-1} \to f_p$ using delayed labels $\mathcal{L}_{p-1}(b)$ (+ $\mathcal{B}_{p-1}$) on current/delayed graph context; validate on $\mathcal{I}_{p-1}^{\text{val}}(S)$ |
| **4. Checkpoint & Buffer** | Freeze $f_1$, populate $\mathcal{B}_1$ | Save $f_p$, update $\mathcal{B}_p$, log compute/VRAM | Save $f_p$, update $\mathcal{B}_p$, log compute/VRAM |

*(Anti-Leakage Invariant for Delay $d = 1$: Under $d = 1$, labels from period $p$ are strictly hidden until period $p + 1$. Note that the unlabelled network traffic of period $p$ IS visible for inference and label-free drift monitoring in Stages 6–7.)*

### 3.2 SOC Label Budget Masks ($b \in \{100\%, 20\%, 5\%\}$) & Allocator Interface
In an operational SOC, analysts can inspect only a small fraction $b \in \{1.00, 0.20, 0.05\}$ of incoming flows per update period. At period $p \ge 2$, the exact integer query budget is:

$$q_p(b) = \max\!\left(1, \; \left\lfloor b \cdot \big|\mathcal{I}_p^{\text{train}}(S)\big| \right\rfloor\right)$$

Stage 4 pre-computes **model-independent** budget masks (for all 5 seeds $s \in \{42, \dots, 46\}$) and defines the exact interface for **model-dependent** active selectors used in Stages 5 and 7:

1. **`budget_random` (Pre-computed in Stage 4):** Uniform random sample of $q_p(b)$ indices from $\mathcal{I}_p^{\text{train}}(S)$ without accessing ground-truth labels (models realistic unguided SOC sampling).
2. **`budget_stratified_oracle` (Pre-computed in Stage 4 — Upper Bound Only):** Class-stratified sample of $q_p(b)$ indices (guaranteeing $\ge \min(5, n_c)$ samples per active class) used solely as a reference ceiling to measure how close active selectors get to oracle sampling.
3. **Model-Dependent Active Allocator Contract (Invoked in Stages 5 & 7):**
   ```text
   select_budgeted_indices(
       candidate_flow_ids: ndarray[int64],    // Shape (M,) — I_p^train(S)
       acquisition_scores: ndarray[float32],  // Shape (M,) — Entropy (Stage 5) or Drift (Stage 7 C4)
       budget_q: int,                         // Exact q_p(b) from Stage 4 manifest
       tie_break_seed: int
   ) -> ndarray[int64]                        // Shape (budget_q,) — Selected flow_ids
   ```
   * **Prediction-Entropy Score (Stage 5 Baseline):** $H(i) = -\sum_{c} \hat{p}_{i, c} \ln(\hat{p}_{i, c} + 10^{-12})$.
   * **Explanation-Drift Score (Stage 7 `DTUS+` / `C4`):** Label-free attribution drift $D(i)$ between current and previous snapshot/model.

### 3.3 Replay Memory Budget Grid
Replay memory budgets are frozen at $B \in \{0, 1{,}000, 5{,}000, 20{,}000\}$ stored flows (`0` = no replay). For graph-aware replay (`U5`, `ER-GNN`, and Stage 7's `C1`), the memory accounting rule is **strictly equalised by total stored flows/edges**: if a $k$-hop neighbourhood around an exemplar adds $m$ context edges, those context edges count toward the same $B$-flow cap (or are reported alongside total memory in MB) so subgraph replay never gets an unfair hidden memory advantage over flow-level replay!

---

## 4. Protocol Algorithm 2: Graph-Update Policy State Engine (`U1`–`U5`)

A central contribution of this study is isolating how the **graph-update policy** affects detection, benign plasticity, and explanation drift. Stage 4 specifies one canonical `GraphPolicyEngine` shared by Stage 5 (continual updates) and Stage 6 ($2 \times 2$ drift decomposition).

Let $\mathcal{F}_p = \mathcal{I}_p(S)$ denote the flows arriving in period $p$, and let $\mathcal{M}_{p-1}^{U}$ denote the policy state carried from period $p - 1$.

### 4.1 Formal Policy State Transitions

| Policy ID | Name | Active Edge Set $\mathcal{E}_p^{U}$ at Period $p$ | Host ID Mode | Carried State $\mathcal{M}_p^{U}$ | Memory Complexity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`U1`** | **Rebuild Current Only** | $\mathcal{F}_p$ | Period-local (`src_node_local_K*`) | $\emptyset$ (stateless reset) | $O(|\mathcal{F}_p|)$ |
| **`U2`** | **Cumulative History** | $\bigcup_{q=1}^{p} \mathcal{F}_q$ | Stream-consistent (`src_node_id`) | All prior flows $\bigcup_{q \le p} \mathcal{F}_q$ | $O\!\left(\sum_{q=1}^{p} |\mathcal{F}_q|\right)$ |
| **`U3(TTL)`** | **Sliding Window w/ Expiry** ($\text{TTL} \in \{1, 3, 6\}$) | $\bigcup_{q = \max(1, p - \text{TTL})}^{p} \mathcal{F}_q$ | Stream-consistent | Rolling FIFO of last $\text{TTL}$ periods' flows | $O(\text{TTL} \cdot \overline{|\mathcal{F}|})$ |
| **`U4`** | **Incremental Node-State Carry** | $\mathcal{F}_p$ (current edges only) | Stream-consistent | Detached host embedding table $\mathbf{M}_{p} \in \mathbb{R}^{V \times h}$ | $O(|\mathcal{F}_p| + V \cdot h)$ |
| **`U5`** | **Replay-Subgraph Memory** | $\mathcal{F}_p \cup \mathcal{E}_{\text{sub}}(\mathcal{B}_{p-1}, L^*)$ | Stream-consistent | Exemplar $L^*$-hop subgraphs capped at budget $B$ | $O(|\mathcal{F}_p| + B)$ |

### 4.2 Exact Equations for `U4` (Incremental State) and `U5` (Replay-Subgraph)
* **`U4` Node-State Blending:** Before Layer 1 message passing at period $p$, every host $v \in \mathcal{V}_p$ initialises its Layer-0 representation by blending its frozen-scaled current node features $\mathbf{x}_{v, p}$ with its cached historical embedding $\mathbf{m}_v(p-1)$ (if host $v$ was observed in any period $q < p$):
  $$\mathbf{h}_v^{(0)}(p) = \begin{cases} \gamma \cdot \mathbf{m}_v(p - 1) + (1 - \gamma) \cdot \mathbf{W}_{\text{in}} \mathbf{x}_{v, p} & \text{if } v \in \operatorname{dom}(\mathbf{M}_{p-1}) \\ \mathbf{W}_{\text{in}} \mathbf{x}_{v, p} & \text{otherwise} \end{cases}$$
  with fixed blending weight $\gamma = 0.5$. After completing Period-$p$ training, update the state table without gradients:
  $$\mathbf{m}_v(p) \leftarrow \operatorname{stop\_grad}\!\left(\mathbf{h}_v^{(L^*)}(p)\right) \quad \forall v \in \mathcal{V}_p$$
* **`U5` Replay-Subgraph Extraction:** Given replay exemplar flow IDs $\mathcal{B}_{p-1}$ selected by a continual method, extract the $L^*$-hop incident edge neighbourhood around each exemplar $e \in \mathcal{B}_{p-1}$ from the period in which $e$ arrived (sampling up to $k_{\text{ctx}} = 10$ most temporally adjacent edges per hop), and prune chronologically oldest context edges if $|\mathcal{E}_{\text{sub}}| > B$. At period $p$, `U5` forms the union graph $\mathcal{F}_p \cup \mathcal{E}_{\text{sub}}$ with an explicit boolean mask `is_replay_context` so loss is computed only on labelled training/replay targets (never unlabelled context edges).

### 4.3 Anchor Evaluation Graph Contract (Crucial Hook for Stage 6's $2 \times 2$ Decomposition)
To isolate **Weight-Induced Drift** $f_{p}(G_{p-1})$ from **Policy-Induced Drift** $f_{p-1}(G_{p})$ on fixed anchors $\mathcal{A}$ in Stage 6, the policy engine exposes a deterministic anchor-view builder:

```text
build_anchor_eval_graph(
    anchor_flow_ids: ndarray[int64],   // Shape (A,) — Immutable anchor flows (e.g., from Period 1 Val)
    policy_id: str,                    // U1..U5
    period_p: int,                     // Graph context period p in {1..K}
    policy_state_p: PolicyState        // Active edges / node memory at period p
) -> PyG Data | HeteroData             // Guarantees every anchor in anchor_flow_ids is present & indexed
```

* **Exact Semantics:** If an anchor flow $a \in \mathcal{A}$ has expired from $\mathcal{E}_p^{U}$ (which happens under `U1`, `U3` once $p > 1 + \text{TTL}$, `U4`, or if $a \notin \mathcal{B}$ under `U5`), `build_anchor_eval_graph()` injects the anchor flow $a$ itself as a **probe edge/node** into the period-$p$ graph context $\mathcal{G}_p^{U}$ (preserving its exact frozen Period-1 features $\tilde{\mathbf{x}}_a$ and anonymised endpoints) *without* mutating $\mathcal{G}_p^{U}$ for other nodes!
* **Why this matters:** Under `U2` (cumulative), anchor $a$'s neighbourhood grows with new edges; under `U3` (sliding window), anchor $a$'s old neighbours expire and are replaced by Period-$p$ neighbours of its endpoints; under `U1` (local-ID reset), anchor $a$ sees only its isolated self-edge. Thus $f_{p-1}(G_p)$ cleanly measures pure **Policy-Induced Drift** without crashing on missing anchors!

---

## 5. Period-1 Hyper-Parameter Freezing, Fixed Anchor Sets & Noise-Floor Calibration

### 5.1 Period-1 GNN Backbone Hyper-Parameter Search (Frozen for Stages 5–7)
Per the Study Plan (Section 10.1), all Stage 5 GNN architectures are tuned **strictly on Period 1 Train/Val** (`period_K5 == 1`, using Stage 2's frozen graph $G^*, F^*, N^*$ and Stage 3's frozen task and hop depth $L^*$) with an equal budget of **30 random-search trials** per architecture:

| Backbone | Role in Stage 5 | Search Space (30 Trials on Period 1 Only) |
| :--- | :--- | :--- |
| **`E-GraphSAGE`** | Primary backbone (also used for Stage 4 Noise Floors) | `hidden` $\in \{64, 128, 256\}$; `aggr` $\in \{\text{mean}, \text{max}\}$; `dropout` $\in \{0.1, 0.3, 0.5\}$; `lr` $\in \{10^{-3}, 5 \times 10^{-4}\}$; `fan_out` $\in \{[10, 10], [25, 10]\}$; `loss` $\in \{\text{weighted\_ce}, \text{logit\_adj}\}$ |
| **`E-GAT` (GATv2)** | Attention comparison | `heads` $\in \{2, 4, 8\}$; `hidden` $\in \{64, 128\}$; `dropout` $\in \{0.1, 0.3, 0.5\}$; `lr` $\in \{10^{-3}, 5 \times 10^{-4}\}$ |
| **`GINE`** | Expressiveness comparison | `hidden` $\in \{64, 128\}$; `mlp_depth` $\in \{2, 3\}$; `dropout` $\in \{0.1, 0.3\}$; `lr` $\in \{10^{-3}, 5 \times 10^{-4}\}$ |
| **`HeteroSAGE`** | Active **only if** Stage 2 froze $G^* = \text{G5}$ | `hidden` $\in \{64, 128\}$; `dropout` $\in \{0.1, 0.3\}$; `lr` $\in \{10^{-3}, 5 \times 10^{-4}\}$ |
| **`TGN`** *(Optional)* | Streaming memory comparison (activated if `U4` or `G1` selected) | `memory_dim` $\in \{64, 128\}$; `time_dim` $\in \{16, 32\}$; `lr` $\in \{10^{-3}, 5 \times 10^{-4}\}$ |

The top validation Macro-F1 configuration per backbone is saved permanently in `frozen_stage4_hyperparams.json`. No hyper-parameter is ever re-tuned on Periods $2 \dots K$.

### 5.2 Fixed Anchor Set Construction ($\mathcal{A}^{\text{atk}}$, $\mathcal{A}^{\text{ben}}$)
Explanations must be tracked on **fixed anchor units** selected *before* updates occur so shifts in input distribution cannot masquerade as model explanation drift.

1. **Base Anchor Set ($\mathcal{A}_{\text{base}}$ — Selected strictly from Period 1 Val $\mathcal{I}_1^{\text{val}}$):**
   * **Benign Anchors ($\mathcal{A}_{\text{base}}^{\text{ben}}$):** Sample $n_{\text{ben}} = 500$ benign anchors from $\mathcal{I}_1^{\text{val}}$, stratified equally across three endpoint-degree tertiles (low-, medium-, high-degree hosts) so structural drift is captured across both quiet clients and busy servers.
   * **Base Attack Anchors ($\mathcal{A}_{\text{base}}^{\text{atk}}$):** For every attack class $c \in \mathcal{Y}_1 \setminus \{0\}$, sample $n_c = \min(100, |\mathcal{I}_{1, c}^{\text{val}}|)$ anchors deterministically (using fixed seed `42`).
2. **Emerging-Class Anchor Sets ($\mathcal{A}_{p}^{\text{emg}}$ — For Scenario `S2`):**
   * Whenever a new attack class $c \in \Delta \mathcal{Y}_{\text{S2}}^{(p)}$ first appears in period $p \ge 2$, lock $n_c = \min(100, |\mathcal{I}_{p, c}^{\text{val}}|)$ anchors from $\mathcal{I}_p^{\text{val}}$ immediately upon arrival, so Stage 6 can track post-emergence stability from period $p$ onward.
3. **Unlabelled Drift-Monitoring Anchor Pools ($\mathcal{U}_p$ — For Stage 7 `C4` / `DTUS+`):**
   * For each period $p \in \{1, \dots, K\}$, pre-select a label-free stratified sample of $n_{\text{mon}} = 1{,}000$ unlabelled flows from $\mathcal{I}_p$ (stratified by endpoint degree only—zero label access!) so Stage 7 can compute label-free drift in constant time.

* **Data Shape:** `anchor_manifest.parquet` with columns `[anchor_id, flow_id, scenario, cadence_K, origin_period, y_bin, y_multi, anchor_group, degree_tertile]`, where `anchor_group` $\in \{\text{benign}, \text{attack\_base}, \text{attack\_emerging}\}$.

### 5.3 Canonical Attribution Operators & Drift Metrics (Shared with Stage 6)
To guarantee that Stage 4's noise floors and Stage 6's continual drift measurements are **mathematically identical**, both stages call the same `xai_core` module:

1. **Feature Attribution — Integrated Gradients (IG):**
   For anchor $i$ with input feature vector $\tilde{\mathbf{x}}_i \in \mathbb{R}^{d_{F^*}}$, baseline $\mathbf{b} \in \mathbb{R}^{d_{F^*}}$ (default: Period-1 **Benign median** $\boldsymbol{\mu}_{\text{benign}}^{(1)}$; sensitivity also audited on `zeros` and `train_median`), target predicted class $\hat{c}$ (or anchor's origin class $c_i$ for fixed-logit attribution—both logged, with fixed-logit $c_i$ as primary to isolate reasoning shift even without label flips), and $m = 64$ Riemann steps:
   $$\boldsymbol{\phi}^{\text{IG}}(i; f, G) = (\tilde{\mathbf{x}}_i - \mathbf{b}) \odot \frac{1}{m} \sum_{r=1}^{m} \nabla_{\tilde{\mathbf{x}}_i} z_{i, c_i}\!\left(\mathbf{b} + \frac{r}{m}(\tilde{\mathbf{x}}_i - \mathbf{b});\; f, G\right) \in \mathbb{R}^{d_{F^*}}$$
   Convert to a scale-invariant attribution share vector on the probability simplex:
   $$\hat{\boldsymbol{\phi}}_i = \frac{\left|\boldsymbol{\phi}^{\text{IG}}(i)\right|}{\left\|\boldsymbol{\phi}^{\text{IG}}(i)\right\|_1 + 10^{-12}} \in \Delta^{d_{F^*} - 1}$$
2. **Structural Attribution — GNNExplainer:**
   On the anchor's $L^*$-hop computation subgraph $\mathcal{G}_{L^*}(i) = (\mathcal{V}_{L^*}(i), \mathcal{E}_{L^*}(i))$ (computed on a stratified subset of $n_{\text{struct}} = 200$ anchors—$100$ attack + $100$ benign—for tractable runtime), learn soft edge mask $\mathbf{m}_i \in [0, 1]^{|\mathcal{E}_{L^*}(i)|}$ over $100$ epochs via mutual-information maximisation + mask entropy/size regularisation. Extract:
   * Top-$k_e$ influential edges ($k_e = 10$): $\mathcal{T}_{k_e}(\mathbf{m}_i) \subseteq \mathcal{E}_{L^*}(i)$ (keyed by Stage 1 `flow_id`!).
   * Hop-level attribution share vector $\boldsymbol{\eta}_i \in \Delta^{L^* - 1}$, where $\eta_{i, h}$ is the fraction of total mask mass $\sum_{e} m_{i, e}$ assigned to hop-$h$ edges ($h \in \{1, \dots, L^*\}$).
3. **Five Canonical Drift Metrics Comparing State $A$ vs. State $B$ on Anchor $i$:**
   * **Feature $L_1$ (Total Variation) Drift:**
     $$D_{\text{feat}}^{L_1}(i; A, B) = \frac{1}{2} \left\|\hat{\boldsymbol{\phi}}_i^{A} - \hat{\boldsymbol{\phi}}_i^{B}\right\|_1 \in [0, 1]$$
   * **Feature Top-$k$ Rank Dissimilarity ($k = 10$):**
     $$D_{\text{feat}}^{\text{top-}k}(i; A, B) = 1 - \frac{\left|\operatorname{TopK}\!\left(\hat{\boldsymbol{\phi}}_i^{A}, k\right) \cap \operatorname{TopK}\!\left(\hat{\boldsymbol{\phi}}_i^{B}, k\right)\right|}{k} \in [0, 1]$$
   * **Feature Spearman Rank Distance:**
     $$D_{\text{feat}}^{\text{spear}}(i; A, B) = \frac{1 - \rho_{\text{Spearman}}\!\left(\hat{\boldsymbol{\phi}}_i^{A}, \hat{\boldsymbol{\phi}}_i^{B}\right)}{2} \in [0, 1]$$
   * **Structural Edge-Mask & Hop-Share Drift:**
     $$D_{\text{struct}}^{\text{jac}}(i; A, B) = 1 - \frac{\left|\mathcal{T}_{k_e}(\mathbf{m}_i^{A}) \cap \mathcal{T}_{k_e}(\mathbf{m}_i^{B})\right|}{\left|\mathcal{T}_{k_e}(\mathbf{m}_i^{A}) \cup \mathcal{T}_{k_e}(\mathbf{m}_i^{B})\right|}, \qquad D_{\text{struct}}^{\text{hop}}(i; A, B) = \frac{1}{2} \left\|\boldsymbol{\eta}_i^{A} - \boldsymbol{\eta}_i^{B}\right\|_1$$
   * **NetFlow v3 Temporal Attribution Share Shift:**
     Let $\mathbf{m}_{\text{temp}}^{*} \in \{0, 1\}^{d_{F^*}}$ be Stage 1's temporal mask projected onto $F^*$:
     $$\psi_{\text{temp}}(i) = \sum_{j=1}^{d_{F^*}} m_{\text{temp}, j}^{*} \cdot \hat{\phi}_{i, j} \in [0, 1], \qquad D_{\text{temp}}(i; A, B) = \left|\psi_{\text{temp}}^{B}(i) - \psi_{\text{temp}}^{A}(i)\right|$$

### 5.4 Protocol Algorithm 3: 10-Seed Continuation-Null & Seed-Null Calibrator
Without noise floors, it is impossible to tell whether an explanation shift of $D_{\text{feat}}^{L_1} = 0.08$ represents real drift or ordinary SGD jitter. Stage 4 computes **two empirical null distributions** over $S_{\text{null}} = 10$ independent random seeds (`seeds = [101, ..., 110]`) strictly on Period 1 ($\mathcal{I}_1^{\text{train}}$, $\mathcal{G}_1$, evaluated on fixed anchors $\mathcal{A}_{\text{base}}$):

1. **Continuation-Null ($\mathcal{D}_{\text{null}}^{\text{cont}}$ — Minimum Threshold for Real Drift):**
   * For each seed $s \in \{1, \dots, 10\}$:
     1. Train the frozen primary GNN backbone (`E-GraphSAGE` with Stage 4 frozen hyper-parameters) to convergence on $(\mathcal{G}_1, \mathcal{I}_1^{\text{train}})$ $\to$ checkpoint $f_1^{(s)}$.
     2. Extract anchor attributions $\Phi_1^{(s)} = \big(\hat{\boldsymbol{\phi}}_i^{(s)}, \mathbf{m}_i^{(s)}, \boldsymbol{\eta}_i^{(s)}, \psi_{\text{temp}, i}^{(s)}\big)_{i \in \mathcal{A}_{\text{base}}}$.
     3. Continue training $f_1^{(s)}$ for $E_{\text{cont}} \in \{1, 3, 5\}$ additional epochs on the **exact same Period-1 training data and graph** $(\mathcal{G}_1, \mathcal{I}_1^{\text{train}})$ with update learning rate $\eta_{\text{upd}} \in \{10^{-3}, 10^{-4}\}$ (zero new data, zero drift!) $\to$ checkpoint $f_{1, \text{cont}}^{(s, E_{\text{cont}})}$.
     4. Extract anchor attributions $\Phi_{1, \text{cont}}^{(s, E_{\text{cont}})}$ and compute all five drift metrics $D\big(i;\, \Phi_1^{(s)}, \Phi_{1, \text{cont}}^{(s, E_{\text{cont}})}\big)$.
   * Aggregate across all $10$ seeds and anchors per `anchor_group` (Benign vs. Attack) and per class $c$:
     $$\mu_{\text{cont}}(g, m), \quad \sigma_{\text{cont}}(g, m), \quad \tau_{95}^{\text{cont}}(g, m) = \operatorname{Quantile}_{0.95}\!\left(\mathcal{D}_{\text{null}}^{\text{cont}}(g, m)\right)$$
   * **Noise-Calibrated Drift Score (Consumed by Stages 6 & 7):** Any observed continual drift $D_{\text{obs}}$ is reported both raw and as a noise-normalised excess score:
     $$Z_{\text{cont}}(D_{\text{obs}}) = \frac{D_{\text{obs}} - \mu_{\text{cont}}}{\sigma_{\text{cont}} + 10^{-8}}, \qquad \text{ExceedsFloor}(D_{\text{obs}}) = \mathbb{I}\!\left(D_{\text{obs}} > \tau_{95}^{\text{cont}}\right)$$

2. **Seed-Null ($\mathcal{D}_{\text{null}}^{\text{seed}}$ — Conservative Upper Reference):**
   * Across all $\binom{10}{2} = 45$ unordered pairs of distinct seeds $(s_1, s_2)$ trained independently from scratch on $(\mathcal{G}_1, \mathcal{I}_1^{\text{train}})$, compute $D\big(i;\, \Phi_1^{(s_1)}, \Phi_1^{(s_2)}\big)$ on $\mathcal{A}_{\text{base}}$.
   * Compute $\mu_{\text{seed}}(g, m)$, $\sigma_{\text{seed}}(g, m)$, and $\tau_{95}^{\text{seed}}(g, m) = \operatorname{Quantile}_{0.95}(\mathcal{D}_{\text{null}}^{\text{seed}}(g, m))$.
   * **Interpretation Bands for Stage 6:**
     * $D_{\text{obs}} \le \tau_{95}^{\text{cont}}$: **Within Noise Floor** (statistically indistinguishable from SGD jitter).
     * $\tau_{95}^{\text{cont}} < D_{\text{obs}} \le \tau_{95}^{\text{seed}}$: **Real Moderate Drift** (exceeds continuation noise, within re-initialisation variance).
     * $D_{\text{obs}} > \tau_{95}^{\text{seed}}$: **Severe Structural/Reasoning Drift** (exceeds independent retraining variance).

3. **Period-1 Sanity & IG-Baseline Audit (Pre-Check):**
   * Verify IG stability across baselines $\{\text{zeros}, \text{train\_median}, \text{benign\_median}\}$ and integration steps $\{32, 64, 128\}$ on 1 seed of $f_1^{(1)}$, locking the canonical IG parameters in `noise_floors.json`.
   * Run Adebayo et al. (2018) **Parameter Randomisation Sanity Check** on $f_1^{(1)}$ vs. randomly initialised $f_{\text{rand}}$; verify mean drift $D(\Phi_1^{(1)}, \Phi_{\text{rand}}) > \tau_{95}^{\text{seed}}$ (confirming the explainer is sensitive to learned weights).

---

## 6. End-to-End Pseudocode (Stage 4)

```text
ALGORITHM Stage4_ContinualProtocolAndNoiseFloors(dataset_id, K_list=[5, 10],
                                                 tune_trials=30,
                                                 eval_seeds=[42, 43, 44, 45, 46],
                                                 null_seeds=[101..110]):

    // ---------------------------------------------------------
    // 4.0 Load Immutable Stage 1, Stage 2, and Stage 3 Artifacts
    // ---------------------------------------------------------
    recipe      <- LoadStage2Recipe(dataset_id)       // G*, F*, N*, loss_type, prediction_unit
    task_cfg    <- LoadStage3Task(dataset_id)         // primary_task, L*, anchor_unit
    topo        <- LoadStage1Topology(dataset_id)
    labels      <- LoadStage1LabelsAndPeriods(dataset_id)
    audit       <- LoadStage1AuditReport(dataset_id)

    // Fit & freeze K=10 node scaler strictly on Period-1 Train of K=10 (zero leakage)
    X_raw_K10, X_sc_K10, prep_K10 <- LoadStage1Features(dataset_id, K=10)
    idx_tr1_K10 <- Where(labels.period_K10 == 1 AND labels.split_K10 == 0)
    node_scaler_K10 <- FitNodeScalerStrictlyOnSlice(topo[idx_tr1_K10], X_raw_K10[idx_tr1_K10], recipe)

    // ---------------------------------------------------------
    // 4.1 Build Chronological Scenario Streams (S1, S2, S3) & Budget Masks
    // ---------------------------------------------------------
    streams_all <- {}
    budgets_all <- {}
    FOR K IN K_list:
        M_K <- audit.period_class_matrix[K]
        masks_K, sched_K <- BuildScenarioStreams(labels, M_K, K, n_min=20)
        streams_all[K]   <- {masks_K, sched_K}

        // Pre-compute deterministic label-budget masks (b in {1.0, 0.20, 0.05})
        FOR S IN ["S1", "S2", "S3"]:
            FOR b IN [1.00, 0.20, 0.05]:
                budgets_all[(K, S, b)] <- GenerateBudgetMasks(
                    labels, masks_K[S], K, b, modes=["random", "stratified_oracle"], seeds=eval_seeds
                )

    // ---------------------------------------------------------
    // 4.2 Period-1 Hyper-Parameter Search (Frozen for All Stage 5 Backbones)
    // ---------------------------------------------------------
    X_raw_K5, X_sc_K5, prep_K5 <- LoadStage1Features(dataset_id, K=5)
    idx_tr1  <- Where(labels.period_K5 == 1 AND labels.split_K5 == 0)
    idx_val1 <- Where(labels.period_K5 == 1 AND labels.split_K5 == 1)
    G_tr1  <- build_graph(topo[idx_tr1],  X_raw_K5[idx_tr1],  X_sc_K5[idx_tr1],  prep_K5.masks[recipe.F], recipe)
    G_val1 <- build_graph(topo[idx_tr1 U idx_val1], X_raw_K5[idx_tr1 U idx_val1],
                          X_sc_K5[idx_tr1 U idx_val1], prep_K5.masks[recipe.F], recipe)

    backbones <- ["E-GraphSAGE", "E-GAT", "GINE"]
    IF recipe.graph_id == "G5": backbones.Append("HeteroSAGE")
    IF recipe.graph_id == "G1": backbones.Append("TGN")

    frozen_hparams <- {}
    FOR arch IN backbones:
        best_cfg, val_f1 <- RandomSearchPeriod1(arch, G_tr1, G_val1, idx_val1,
                                                task_cfg, n_trials=tune_trials, seed=42)
        frozen_hparams[arch] <- {best_cfg, val_f1}

    // ---------------------------------------------------------
    // 4.3 Construct Fixed Anchor Sets (Base, Emerging, Unlabelled Monitor)
    // ---------------------------------------------------------
    anchors_df <- BuildFixedAnchorManifest(
        topo, labels, streams_all, K_list,
        n_benign=500, n_per_attack=100, n_struct_subset=200, n_unlabelled_mon=1000, seed=42
    )
    SaveParquet(dataset_id, "anchor_manifest.parquet", anchors_df)

    // ---------------------------------------------------------
    // 4.4 Calibrate 10-Seed Continuation-Null & Seed-Null Noise Floors
    // ---------------------------------------------------------
    A_base   <- FilterAnchors(anchors_df, cadence_K=5, scenario="S1", group_in=["benign", "attack_base"])
    A_struct <- FilterStructSubset(A_base)                      // 100 attack + 100 benign
    b_benign <- Median(X_sc_K5[idx_tr1][labels.y_bin[idx_tr1] == 0][:, prep_K5.masks[recipe.F]], axis=0)
    m_temp_F <- prep_K5.masks["m_temp"][prep_K5.masks[recipe.F]]

    base_attributions <- {}      // seed -> AttributionTensorDict
    cont_drift_records <- []     // Continuation-null samples
    seed_drift_records <- []     // Seed-null pairwise samples

    FOR s IN null_seeds:
        // Train converged Period-1 primary model
        model_s <- TrainPrimaryModelPeriod1(frozen_hparams["E-GraphSAGE"], G_tr1, G_val1,
                                            idx_val1, task_cfg, seed=s)
        Phi_s <- ExtractAttributions(model_s, G_val1, A_base, A_struct,
                                     ig_baseline=b_benign, ig_steps=64, m_temp=m_temp_F)
        base_attributions[s] <- Phi_s
        SaveCheckpoint(dataset_id, f"null_base_seed{s}.pt", model_s)

        // Continuation-Null: continue on EXACT same Period-1 data & graph
        FOR E_cont IN [1, 3, 5]:
            FOR lr_upd IN [1e-3, 1e-4]:
                model_cont <- ContinueTrainSameData(Copy(model_s), G_tr1, epochs=E_cont, lr=lr_upd, seed=s+1000)
                Phi_cont   <- ExtractAttributions(model_cont, G_val1, A_base, A_struct,
                                                  ig_baseline=b_benign, ig_steps=64, m_temp=m_temp_F)
                drifts <- ComputeFiveDriftMetrics(Phi_s, Phi_cont, A_base, A_struct)
                cont_drift_records.Append({seed: s, E_cont: E_cont, lr_upd: lr_upd, drifts: drifts})

    // Seed-Null: all C(10, 2) = 45 distinct seed pairs
    FOR (s1, s2) IN UnorderedPairs(null_seeds):
        drifts_pair <- ComputeFiveDriftMetrics(base_attributions[s1], base_attributions[s2], A_base, A_struct)
        seed_drift_records.Append({s1: s1, s2: s2, drifts: drifts_pair})

    // Aggregate per-group (Benign vs Attack) & per-class noise floors (mean, std, q95)
    noise_floors <- AggregateNoiseFloorDistributions(cont_drift_records, seed_drift_records, A_base)

    // Pre-checks: IG baseline sensitivity & Adebayo parameter-randomisation sanity test
    ig_sens <- RunIGBaselineAndStepSensitivity(base_attributions[null_seeds[0]], G_val1, A_base,
                                               baselines=["zeros", "train_median", "benign_median"],
                                               steps=[32, 64, 128])
    sanity  <- RunParameterRandomisationSanity(base_attributions[null_seeds[0]], G_val1, A_base, noise_floors)

    // ---------------------------------------------------------
    // 4.5 Verify U1..U5 Policy Engine Contract, Save Artifacts & Exit Gate
    // ---------------------------------------------------------
    UnitTestPolicyEngineU1ToU5(topo, X_raw_K5, X_sc_K5, prep_K5, recipe, A_base)

    SaveJSON(dataset_id, "protocol_config.json", {K_list, scenarios: ["S1","S2","S3"],
                                                  label_delays: [0, 1], label_budgets: [1.0, 0.20, 0.05],
                                                  memory_budgets: [0, 1000, 5000, 20000],
                                                  u3_ttls: [1, 3, 6], node_scaler_K10})
    SaveStreamsAndBudgets(dataset_id, streams_all, budgets_all)
    SaveJSON(dataset_id, "frozen_stage4_hyperparams.json", frozen_hparams)
    SaveJSON(dataset_id, "noise_floors.json", {noise_floors, ig_sens, sanity})
    RunStage4ExitGateAssertions(dataset_id)
    RETURN protocol_manifest
```

---

## 7. Output Artifact Contract (Interface to Stages 5–7)

Every dataset writes an immutable directory under `artifacts/stage4/{dataset_id}/`. **Stages 5, 6, and 7 never regenerate streams, anchor IDs, hyper-parameters, or noise floors**; they load these exact versioned artifacts.

```text
artifacts/stage4/{dataset_id}/
├── protocol_config.json              # Frozen K, delays, budgets, TTLs, K=10 node scaler, IG defaults
├── scenario_streams_K5.npz           # Boolean masks (N,) for S1, S2, S3 + JSON class schedules
├── scenario_streams_K10.npz          # Same for K=10 cadence
├── label_budget_masks_K5.npz         # Deterministic random & oracle masks per (S, p, b, seed)
├── label_budget_masks_K10.npz        # Same for K=10 cadence
├── frozen_stage4_hyperparams.json    # Frozen Period-1 tuned hyper-parameters for all Stage 5 GNNs
├── anchor_manifest.parquet           # Fixed Base, Emerging & Unlabelled-Monitor anchors (flow_id keyed)
├── noise_floors.json                 # Continuation-Null & Seed-Null mean/std/q95 per metric, group & class
├── null_distributions_raw.parquet    # Per-anchor null drift samples (for exact Stage 6 statistical tests)
└── null_checkpoints/                 # 10 Period-1 converged base checkpoints (reusable as Stage 5 seed starts)
```

### 7.1 Exact Tensor & Table Contracts

| Artifact | Shape / Keying | Dtype | Guaranteed Invariants |
| :--- | :--- | :--- | :--- |
| `scenario_streams_K*.npz` | `mask_S1`, `mask_S2`, `mask_S3`: $(N,)$ | `bool` | Strictly respects Stage 1 `flow_id` order; in `S2`, no class appears before its scheduled wave |
| `label_budget_masks_K*.npz` | Per `(S, p, b, mode, seed)`: $(N_p^{\text{train}},)$ | `bool` | Exact sum equals $q_p(b)$; strictly subset of `split_K* == 0` (zero validation leakage) |
| `anchor_manifest.parquet` | $(A_{\text{total}}, 9)$ | `int64`/`str` | Every Base anchor comes strictly from `period == 1 & split == 1`; zero overlap with training flows |
| `noise_floors.json` | Nested dict `(null_type, group, metric)` | `float64` | Contains finite `mean`, `std`, `q95` for all 5 drift metrics; strictly $\tau_{95}^{\text{cont}} \le \tau_{95}^{\text{seed}}$ (logged if violated) |

### 7.2 Reusable Library Contracts (Shared with Stages 5–7)
Stage 4 exports three tested modules so Stages 5, 6, and 7 share identical mechanics:
1. **`GraphPolicyEngine` (`U1`–`U5`):** Manages `.step(period_p, replay_buffer)` and `.build_anchor_eval_graph(anchor_ids, period_p, policy_state)` for both Stage 5 training and Stage 6's $2 \times 2$ decomposition.
2. **`xai_core` Module:** Provides `compute_ig_attributions()`, `compute_gnnexplainer_masks()`, and `compute_five_drift_metrics()`, guaranteeing bit-for-bit identical attribution math between Stage 4 noise floors and Stage 6 drift measurements.
3. **`select_budgeted_indices()` Interface:** Standardised budget selector shared by Stage 4 (Random/Oracle), Stage 5 (Prediction Entropy), and Stage 7 (`C4` / `DTUS+`).

---

## 8. Automated Exit Gate (Verification Checklist Before Stage 5)

Stage 4 is marked **COMPLETE** only when all 9 automated assertions pass:

1. **Zero Future-Period Training Leakage:** Assert every hyper-parameter search trial and every noise-floor checkpoint trained strictly on `period == 1 & split == 0` (zero reads on `period >= 2` during tuning or null calibration).
2. **Strict Chronological Stream Integrity:** Assert that within `S1`, `S2`, and `S3`, all retained flows preserve non-decreasing `t_start_ms`, and in `S2` no flow with class $c \notin \mathcal{Y}_{\text{S2}}^{(p)}$ is unmasked in period $p$.
3. **S3 Blackout Integrity:** Assert zero flows of $\mathcal{Y}_{\text{rec}}$ are unmasked in $\mathcal{P}_{\text{gap}}$, and at least $n_{\min}$ flows of each class in $\mathcal{Y}_{\text{rec}}$ reappear in $\mathcal{P}_{\text{ret}}$.
4. **Label Budget Exactness & Split Isolation:** Assert every pre-computed budget mask selects strictly $q_p(b)$ indices from $\mathcal{I}_p^{\text{train}}(S)$ with zero overlap with $\mathcal{I}_p^{\text{val}}(S)$.
5. **Anchor Immutability & Train Disjointness:** Assert `set(base_anchor_flow_ids).isdisjoint(set(period1_train_flow_ids))` and verify both `benign` and `attack_base` groups are non-empty.
6. **Policy Engine `U1`–`U5` Unit Tests:**
   * Assert `U1` uses period-local host IDs with zero state carryover.
   * Assert `U3(TTL)` contains zero edges older than $p - \text{TTL}$.
   * Assert `U4` stops gradients across periods (`m_v.requires_grad == False`).
   * Assert `U5` total replay+context edges never exceed memory budget $B$.
   * Assert `build_anchor_eval_graph()` returns valid, finite logits for $100\%$ of anchors in $\mathcal{A}_{\text{base}}$ at every period $p \in \{1, \dots, K\}$ across all 5 policies.
7. **Noise-Floor Statistical Sanity:** Assert all 10 seeds converged cleanly on Period 1 (`val_macro_f1 > 0.50`), zero `NaN`/`Inf` attributions occurred, and $\tau_{95}^{\text{cont}}$ is strictly finite and positive.
8. **Parameter-Randomisation Sanity Pass:** Assert Adebayo parameter-randomisation drift exceeds $\tau_{95}^{\text{seed}}$ on Period-1 validation anchors (confirming IG is faithful to learned model weights).
9. **$K = 10$ Node-Scaler Hygiene:** Assert `node_scaler_K10` was fitted exclusively on `period_K10 == 1 & split_K10 == 0` and produces zero `NaN`/`Inf` across all 10 periods.
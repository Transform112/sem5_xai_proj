# Stage 1 Technical Guide: Data Foundation, Anonymisation & Frozen Preprocessing

**Project:** Updating Graph-Based Intrusion Detectors Under Drift on NetFlow v3  
**Document:** Stage 1 of 7 | **Status:** Pre-Implementation Specification (v1.0)  
**Inputs:** Raw NetFlow v3 CSV/Parquet files (`NF-UNSW-NB15-v3`, `NF-CSE-CIC-IDS2018-v3`, `NF-ToN-IoT-v3`)  
**Outputs:** Versioned, immutable, leakage-free canonical tables, frozen preprocessors, feature masks, and period manifests consumed by Stages 2–7.

---

## 1. Global 7-Stage Pipeline & Connectivity Map

To guarantee modularity, reproducibility, and zero silent bugs across stages, the project is partitioned into **7 independent stages**. Every stage reads immutable artifacts from earlier stages, performs its computations, passes an automated **Exit Gate**, and writes versioned artifacts to disk.

| Stage | Name | Primary Consumed Artifacts | Primary Produced Artifacts |
| :--- | :--- | :--- | :--- |
| **Stage 1 (This Doc)** | **Data Foundation & Frozen Preprocessing** | Raw NetFlow v3 datasets | Cleaned canonical flows (`.parquet`), Period/Split indices, Anonymised Host IDs, Frozen Scalers/Masks (`F1`, `F2`, `F6`), Audit Report |
| **Stage 2** | **Graph Suitability & Tabular Ceilings (RQ1)** | Stage 1 artifacts | Tabular baselines (`XGBoost`, `RF`, `MLP`, `T4` rolling host aggregates), Graph builders (`G1`–`G6`), `T1`–`T7` test scores, **Frozen Graph + Feature Recipe** |
| **Stage 3** | **Actionable Tasks & Attack Chains (RQ2)** | Stage 1 + Stage 2 frozen recipe | Edge, Node, and Subgraph/Chain datasets & evaluations, stepping-stone prevalence report, **Frozen Task Formulation** |
| **Stage 4** | **Continual Stream Protocol & Noise Floors** | Stage 1 + Stage 2 + Stage 3 | Scenario streams (`S1`–`S3`), Label-budget masks ($5\%, 20\%, 100\%$), Fixed Anchor Flow sets, **Continuation-Null & Seed-Null Noise Floors** |
| **Stage 5** | **Continual Learning & Graph-Update Policies (RQ3)** | Stage 1–4 artifacts | Trained model checkpoints across `U1`–`U5` and CL methods (`EWC`, `TWP`, `Replay`, `DER++`, `ER-GNN`), **Attack Stability vs. Benign Plasticity** metrics |
| **Stage 6** | **GNN Explanation Drift & $2 \times 2$ Decomposition (RQ4)** | Stage 4 anchors/nulls + Stage 5 checkpoints | Feature/Structural drift tensors, **$2 \times 2$ Weight-vs-Policy Drift Decomposition**, NetFlow v3 Temporal Attribution Shift, Sanity/Faithfulness scores |
| **Stage 7** | **Drift Signal Utility & Custom Algorithms C1–C4 (RQ5)** | Stage 4–6 artifacts | Lead-lag forgetting analysis, 5% label-budget allocation benchmarks, triggered custom algorithms (`C1`–`C4`), final replication on `NF-ToN-IoT-v3` |

---

## 2. Stage 1 Objectives & Anti-Leakage Invariants

Stage 1 builds the single source of truth for all downstream experiments. It enforces the security ML checklist of Arp et al. (USENIX Security 2022):

1. **Zero Temporal Leakage:** All statistics—variance thresholds, Pearson correlations, feature scalers, clipping bounds, and class priors—are fitted **exclusively** on the training split of **Period 1** ($\mathcal{D}_{1}^{\text{train}}$) and frozen for all subsequent periods $p \in \{2, \dots, K\}$.
2. **Zero Duplicate Leakage:** Exact duplicates are removed *before* chronological partitioning so identical flows never span train/validation/test boundaries.
3. **Zero IP Identity Shortcuts:** Raw IPv4/IPv6 strings are never exposed to any model or feature matrix. They are mapped to deterministic, keyed integer IDs via cryptographic hashing, with explicit support for both *global-stream* IDs (needed for cumulative/sliding graph policies `U2`–`U5`) and *period-local* IDs (for strict anti-memorisation checks).
4. **Explicit Temporal-Feature Tracking:** Every NetFlow v3 temporal feature is tagged in a boolean mask $\mathbf{m}_{\text{temp}}$ so Stage 2 can run the `F6` ablation and Stage 6 can measure temporal attribution drift cleanly.

---

## 3. Input Data Specification

### 3.1 Datasets
Each dataset is processed independently through Stage 1 using the exact same code path, keyed by `dataset_id`:
* `unsw_v3`: `NF-UNSW-NB15-v3` (Primary)
* `cic2018_v3`: `NF-CSE-CIC-IDS2018-v3` (Primary)
* `ton_iot_v3`: `NF-ToN-IoT-v3` (Replication only; processed after protocol freeze)

### 3.2 Raw Column Taxonomy
A raw NetFlow v3 table $\mathbf{T}_{\text{raw}}$ has shape $(N_{\text{raw}}, C_{\text{raw}})$ where $C_{\text{raw}} \approx 55$ (53 NetFlow v3 features + binary `Label` + multi-class `Attack` string). Columns are partitioned into **5 disjoint groups**:

| Group | Symbol | Examples | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| **Identifiers** | $\mathcal{C}_{\text{id}}$ | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT` | Used **only** for graph topology construction & anonymised node indexing; **strictly excluded** from model feature matrices $\mathbf{X}$ |
| **Timestamps** | $\mathcal{C}_{\text{time}}$ | `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` | Used **only** for chronological sorting, windowing, and chain delta $\tau$; **strictly excluded** from $\mathbf{X}$ |
| **Core Flow Features** | $\mathcal{C}_{\text{core}}$ | `IN_BYTES`, `OUT_BYTES`, `IN_PKTS`, `OUT_PKTS`, `PROTOCOL`, `TCP_FLAGS`, `L7_PROTO`, packet-size buckets, throughput | Retained in `F1`, `F2`, and `F6` |
| **NetFlow v3 Temporal Features** | $\mathcal{C}_{\text{temp}}$ | `FLOW_DURATION_MILLISECONDS`, `DURATION_IN`, `DURATION_OUT`, `SRC_TO_DST_IAT_MIN/MAX/AVG/STDDEV`, `DST_TO_SRC_IAT_MIN/MAX/AVG/STDDEV` | Retained in `F1` and `F2`; **excluded** in `F6`; tracked via $\mathbf{m}_{\text{temp}}$ in Stage 6 |
| **Targets** | $\mathcal{C}_{\text{target}}$ | `Label` ($\{0, 1\}$), `Attack` (string category) | Encoded into `y_bin` and `y_multi` |

> **Design Rule:** $\mathcal{C}_{\text{feat}} = \mathcal{C}_{\text{core}} \cup \mathcal{C}_{\text{temp}}$, with $|\mathcal{C}_{\text{feat}}| = d_{\text{F1}}$. Every column in $\mathbf{T}_{\text{raw}}$ must be accounted for in $\mathcal{C}_{\text{id}} \cup \mathcal{C}_{\text{time}} \cup \mathcal{C}_{\text{core}} \cup \mathcal{C}_{\text{temp}} \cup \mathcal{C}_{\text{target}}$; any unmapped column raises an immediate schema assertion error.

---

## 4. Step-by-Step Processing Pipeline, Mathematics & Data Shapes

### Step 1.1: Schema Normalisation & Type Casting
* **Operation:** Strip whitespace from column names, uppercase all column headers, verify all required columns exist against the canonical NetFlow v3 schema, and cast columns to deterministic types (`int64` for timestamps/ports/labels, `float32` for numeric features, `string` for IPs and attack names).
* **Target Encoding:**
  * Binary label: $y_i^{\text{bin}} \in \{0, 1\}$, where $0 = \text{Benign}$ and $1 = \text{Attack}$.
  * Multi-class label: $y_i^{\text{multi}} \in \{0, 1, \dots, C - 1\}$, where $0$ is **always** reserved for `Benign`, and attack classes $1, \dots, C-1$ are sorted alphabetically for deterministic mapping across runs.
* **Data Shape:**
  $$\mathbf{T}_{\text{raw}}: (N_{\text{raw}}, C_{\text{raw}}) \xrightarrow{\text{normalise}} \mathbf{T}_{1}: (N_{\text{raw}}, C_{\text{canon}})$$

---

### Step 1.2: Integrity Audit, Sanitisation & Exact Deduplication
* **Invalid Value Handling:**
  1. Replace $+\infty$ and $-\infty$ in $\mathcal{C}_{\text{feat}}$ with `NaN`.
  2. Drop any row with `NaN` in $\mathcal{C}_{\text{id}}$, $\mathcal{C}_{\text{time}}$, or $\mathcal{C}_{\text{target}}$.
  3. Enforce physical non-negativity on inherently non-negative columns (bytes, packets, durations, inter-arrival times): if a corrupted value $< 0$ occurs, clip to $0$ and log the exact count in `audit_report.json`.
  4. For remaining `NaN` values in $\mathcal{C}_{\text{feat}}$: record the missingness rate per feature. Rows with $> 20\%$ missing features are dropped; remaining `NaN` cells are marked for **median imputation fitted strictly on Period 1 Train** in Step 1.6 (never imputed globally!).
* **Exact Deduplication (Pre-Split):**
  Let the deduplication key for flow $i$ be the tuple of all identifiers, timestamps, features, and targets:
  $$k_i = \big(\text{id}_i, \text{time}_i, \mathbf{x}_i, y_i^{\text{multi}}\big)$$
  Keep the first occurrence of each unique $k_i$. Record the duplicate removal rate:
  $$\rho_{\text{dup}} = 1 - \frac{N_{\text{dedup}}}{N_{\text{valid}}}$$
* **Data Shape:**
  $$\mathbf{T}_{1}: (N_{\text{raw}}, C_{\text{canon}}) \xrightarrow{\text{clean + dedup}} \mathbf{T}_{2}: (N, C_{\text{canon}}), \quad N \le N_{\text{raw}}$$

---

### Step 1.3: Deterministic Chronological Ordering
* **Operation:** Assign each flow a primary event timestamp $t_i = \text{FLOW\_START\_MILLISECONDS}_i$. Verify monotonicity and check for clock anomalies (e.g., $t_i^{\text{end}} < t_i^{\text{start}}$).
* **Deterministic Sort:** Sort $\mathbf{T}_2$ in ascending order by:
  $$\big(t_i^{\text{start}},\; t_i^{\text{end}},\; \text{IPV4\_SRC\_ADDR}_i,\; \text{IPV4\_DST\_ADDR}_i,\; \text{L4\_SRC\_PORT}_i,\; \text{L4\_DST\_PORT}_i\big)$$
  Assign a permanent, contiguous integer identifier `flow_id` $\in \{0, 1, \dots, N-1\}$ to every flow.
* **Invariant:** For all $i < j$, $t_i^{\text{start}} \le t_j^{\text{start}}$.
* **Data Shape:** $\mathbf{T}_3: (N, C_{\text{canon}} + 1)$ (adding `flow_id`).

---

### Step 1.4: Chronological Period Partitioning & Time-Ordered Splits
Stage C requires evaluating both coarse ($K = 5$) and fine ($K = 10$) update cadences. Stage 1 pre-computes **both** period assignments so every downstream stage uses identical chronological boundaries.

* **Equal-Count (Quantile) Chronological Partitioning:**
  Because network traffic is bursty, equal-duration calendar windows often produce empty or single-class periods. We partition the sorted stream of $N$ flows into $K$ contiguous chronological periods of approximately $N/K$ flows:
  $$p_K(i) = \min\!\left(K, \; \left\lfloor \frac{i \cdot K}{N} \right\rfloor + 1\right) \in \{1, 2, \dots, K\}$$
  *(Boundary Tie-Breaking Rule: If flows at the boundary between period $p$ and $p+1$ share the exact same millisecond timestamp $t_i^{\text{start}}$, all flows sharing that timestamp are assigned to period $p$ so no millisecond is split across periods.)*

* **Within-Period Time-Ordered Train / Validation Split:**
  Within each period $p \in \{1, \dots, K\}$, let $\mathcal{I}_p = \{i \mid p_K(i) = p\}$ be the ordered index set of size $N_p = |\mathcal{I}_p|$. Following Stage C's protocol, the first $80\%$ of flows form the period's training set and the last $20\%$ (strictly time-ordered) form the period's validation set:
  $$\mathcal{I}_p^{\text{train}} = \mathcal{I}_p\big[0 : \lfloor 0.8 \, N_p \rfloor\big], \qquad \mathcal{I}_p^{\text{val}} = \mathcal{I}_p\big[\lfloor 0.8 \, N_p \rfloor : N_p\big]$$
  *(Note: In Stage 4/5 test-then-train evaluation, the full period $\mathcal{I}_{p+1}$ serves as the unseen test set for the model updated through period $p$, before the model is subsequently trained on $\mathcal{I}_{p+1}^{\text{train}}$ and validated on $\mathcal{I}_{p+1}^{\text{val}}$.)*

* **Data Shapes:**
  * Period vectors: $\mathbf{p}_{5} \in \{1,\dots,5\}^{N}$, $\mathbf{p}_{10} \in \{1,\dots,10\}^{N}$ (`int8`).
  * Split masks: $\mathbf{s}_{5}, \mathbf{s}_{10} \in \{0, 1\}^{N}$ (`int8`, where $0 = \text{train}$, $1 = \text{val}$).

---

### Step 1.5: Default IP Anonymisation & Ephemeral Port Collapsing
To eliminate IP memorisation shortcuts (Arp et al., 2022) while preserving graph topology:

1. **Keyed Cryptographic Host Hashing (Stream-Consistent):**
   Generate a random 256-bit secret salt $\kappa_{\text{stream}}$ (stored only in Stage 1's private audit metadata, never exposed to models). Map every IP string $a$ to a deterministic 64-bit hash:
   $$h_{\text{stream}}(a) = \text{HMAC-SHA256}(\kappa_{\text{stream}}, a) \bmod 2^{63}$$
   Then compress the set of unique hashes into contiguous integer node IDs:
   $$\text{src\_node\_id}_i, \; \text{dst\_node\_id}_i \in \{0, 1, \dots, V - 1\}$$
   where $V$ is the total number of unique hosts across the dataset.
   * *Why contiguous integer IDs?* PyTorch Geometric (`PyG`) and DGL require $0$-indexed integer node tensors `edge_index` of shape $(2, E)$.
   * *Why stream-consistent IDs?* Graph-update policies `U2` (cumulative), `U3` (sliding window), `U4` (incremental node state), and `U5` (replay subgraph) must recognise when the same anonymised host reappears across adjacent periods without knowing its real IP.

2. **Period-Local Host IDs (for Strict Identity-Reset Controls):**
   Also compute a per-period salted mapping $\text{src\_node\_local}_i, \text{dst\_node\_local}_i$ using period-specific salt $\kappa_p = \text{SHA256}(\kappa_{\text{stream}} \,\|\, p)$. This guarantees that even node-index ordering cannot carry identity across periods when testing policy `U1` (rebuild per period).

3. **Ephemeral Port Collapsing (for Endpoint Graph `G2` and Service Graph `G5`):**
   Following IANA port ranges, collapse ephemeral ports ($\ge 49152$) into a single canonical token `EPHEMERAL_PORT = -1`, while preserving well-known ($0\text{--}1023$) and registered ($1024\text{--}49151$) service ports:
   $$\tilde{q}_i = \begin{cases} q_i & \text{if } 0 \le q_i < 49152 \\ -1 & \text{if } q_i \ge 49152 \end{cases}$$
   Compute anonymised endpoint IDs for `G2`:
   $$\text{src\_ep\_id}_i = \operatorname{idx}\big(\text{src\_node\_id}_i, \tilde{q}_i^{\text{src}}\big), \qquad \text{dst\_ep\_id}_i = \operatorname{idx}\big(\text{dst\_node\_id}_i, \tilde{q}_i^{\text{dst}}\big)$$

* **Raw IP Purge:** Drop `IPV4_SRC_ADDR` and `IPV4_DST_ADDR` permanently from the canonical output table.
* **Data Shape:** Graph-topology index table $\mathbf{E}_{\text{topo}}$ of shape $(N, 8)$ (`int64`):
  `[flow_id, t_start_ms, t_end_ms, src_node_id, dst_node_id, src_ep_id, dst_ep_id, dst_service_port]` (plus `src_node_local`, `dst_node_local`).

---

### Step 1.6: Feature Configurations (`F1`, `F2`, `F6`) & Frozen Preprocessing
All transformations below are fitted **strictly on $\mathcal{D}_{1}^{\text{train}}$** (the training split of Period 1 under $K=5$, and independently under $K=10$, yielding two frozen preprocessor bundles `prep_K5` and `prep_K10` so neither cadence leaks future data).

Let $\mathbf{X}^{(1)} \in \mathbb{R}^{N_1^{\text{train}} \times d_{\text{F1}}}$ denote the raw feature matrix of $\mathcal{D}_1^{\text{train}}$.

1. **Median Imputation (Fitted on $\mathcal{D}_1^{\text{train}}$):**
   For each feature $j \in \{1, \dots, d_{\text{F1}}\}$, compute the training median:
   $$m_j^{(1)} = \operatorname{median}\!\big(\{x_{ij} \mid i \in \mathcal{I}_1^{\text{train}},\; x_{ij} \text{ not NaN}\}\big)$$
   Replace any missing value in any period with $m_j^{(1)}$.

2. **Heavy-Tail Signed Log Transform:**
   NetFlow byte counts, packet counts, durations, and inter-arrival times span $6\text{--}9$ orders of magnitude. For every continuous heavy-tailed feature $j \in \mathcal{C}_{\text{skew}}$ (identified automatically on $\mathcal{D}_1^{\text{train}}$ where sample skewness $|\gamma_1(j)| > 2.0$ and $\max_i |x_{ij}| > 100$):
   $$u_{ij} = \operatorname{sign}(x_{ij}) \cdot \ln\!\big(1 + |x_{ij}|\big)$$
   For non-skewed / bounded features (e.g., flags, ratios), $u_{ij} = x_{ij}$.

3. **Robust Standardisation + Outlier Clipping (Fitted on $\mathcal{D}_1^{\text{train}}$):**
   To prevent extreme future traffic bursts from causing exploding GNN gradients without leaking future test distributions, apply Robust Scaling using Period-1 median $q_{50, j}^{(1)}$ and interquartile range $\text{IQR}_j^{(1)} = q_{75, j}^{(1)} - q_{25, j}^{(1)}$. If $\text{IQR}_j^{(1)} < 10^{-6}$ (e.g., sparse binary flags), fall back to standard deviation $\sigma_j^{(1)}$:
   $$s_j^{(1)} = \begin{cases} \text{IQR}_j^{(1)} & \text{if } \text{IQR}_j^{(1)} \ge 10^{-6} \\ \sigma_j^{(1)} & \text{if } \text{IQR}_j^{(1)} < 10^{-6} \text{ and } \sigma_j^{(1)} \ge 10^{-6} \\ 1.0 & \text{otherwise} \end{cases}$$
   $$\tilde{x}_{ij} = \operatorname{clip}\!\left(\frac{u_{ij} - q_{50, j}^{(1)}}{s_j^{(1)}}, \; -10.0, \; +10.0\right)$$
   *(Note: Clipping bounds $[-10, +10]$ are fixed constants, never re-fitted on later periods.)*

4. **Feature Set Boolean Masks (`F1`, `F2`, `F6`):**
   Rather than duplicating feature matrices on disk, Stage 1 stores one canonical scaled matrix $\tilde{\mathbf{X}} \in \mathbb{R}^{N \times d_{\text{F1}}}$ (`float32`) and three exact boolean column masks computed on $\mathcal{D}_1^{\text{train}}$:
   * **Mask `F1` (All Non-ID Features):** $\mathbf{m}_{\text{F1}} = \mathbf{1}_{d_{\text{F1}}} \in \{0, 1\}^{d_{\text{F1}}}$.
   * **Mask `F2` (Variance + Correlation Pruning):**
     1. Drop zero/near-zero variance features on $\mathcal{D}_1^{\text{train}}$: $\operatorname{Var}(u_{\cdot, j}) < 10^{-8}$.
     2. Compute the Pearson correlation matrix $\mathbf{R}^{(1)} \in [-1, 1]^{d \times d}$ on $\mathcal{D}_1^{\text{train}}$:
        $$R_{jk}^{(1)} = \frac{\sum_{i \in \mathcal{I}_1^{\text{train}}} (u_{ij} - \bar{u}_j)(u_{ik} - \bar{u}_k)}{\sqrt{\sum_i (u_{ij} - \bar{u}_j)^2} \sqrt{\sum_i (u_{ik} - \bar{u}_k)^2}}$$
     3. Greedily prune pairs with $|R_{jk}^{(1)}| > 0.95$: between $j$ and $k$, drop the feature with higher mean absolute correlation to all other features.
     4. Result: $\mathbf{m}_{\text{F2}} \in \{0, 1\}^{d_{\text{F1}}}$ with $d_{\text{F2}} = \|\mathbf{m}_{\text{F2}}\|_1$ active features.
   * **Mask `F6` (No-Temporal Ablation):**
     $$m_{\text{F6}, j} = \begin{cases} 0 & \text{if feature } j \in \mathcal{C}_{\text{temp}} \\ 1 & \text{otherwise} \end{cases}$$
     And store the complementary **Temporal Group Mask** $\mathbf{m}_{\text{temp}} = \mathbf{1} - \mathbf{m}_{\text{F6}}$ for Stage 6's NetFlow v3 temporal attribution shift analysis.

5. **Period-1 Class Weights & Logit-Adjustment Priors (Fitted on $\mathcal{D}_1^{\text{train}}$):**
   Let $n_c^{(1)}$ be the count of class $c$ in $\mathcal{D}_1^{\text{train}}$ (for classes present in Period 1, denoted $\mathcal{Y}_1$). Compute:
   * Empirical class prior: $\pi_c^{(1)} = \frac{n_c^{(1)}}{N_1^{\text{train}}}$.
   * Inverse-frequency balanced weight (smoothed to prevent instability on ultra-rare classes):
     $$w_c^{(1)} = \frac{N_1^{\text{train}}}{|\mathcal{Y}_1| \cdot \max(n_c^{(1)}, 1)}$$
   * Logit-adjustment offset vector (Menon et al., ICLR 2021): $\boldsymbol{\tau}_{\text{LA}}^{(1)} = \tau_{\text{la}} \ln(\boldsymbol{\pi}^{(1)} + 10^{-12})$ with $\tau_{\text{la}} = 1.0$.

* **Data Shapes:**
  * Scaled feature matrix: $\tilde{\mathbf{X}} \in \mathbb{R}^{N \times d_{\text{F1}}}$ (`float32`)
  * Raw-unscaled (imputed) matrix for tree baselines (`XGBoost`/`RF` in Stage 2): $\mathbf{X}_{\text{raw\_imp}} \in \mathbb{R}^{N \times d_{\text{F1}}}$ (`float32`)
  * Feature masks: $\mathbf{m}_{\text{F1}}, \mathbf{m}_{\text{F2}}, \mathbf{m}_{\text{F6}}, \mathbf{m}_{\text{temp}} \in \{0, 1\}^{d_{\text{F1}}}$ (`bool`)

---

### Step 1.7: Optional Deterministic Subsampling Protocol (Scale Guard)
For very large datasets (specifically `NF-CSE-CIC-IDS2018-v3`, which exceeds $15\text{M}$ flows), full-graph construction on a single GPU may exceed RAM. If $N > N_{\max}$ (e.g., $N_{\max} = 2{,}000{,}000$ flows), apply **Stratified Time-Block Subsampling** *before* Step 1.4, and log it in the manifest:
* Preserve $100\%$ of rare attack classes (classes with $< 20{,}000$ flows).
* Downsample majority classes (Benign and dominant DoS/DDoS floods) uniformly within each 5-minute time bin using a fixed seed (`seed = 42`), preserving the chronological attack schedule and host-neighbourhood connectivity (sampling by *host-pair conversation* rather than isolated flows where possible).
* **Rule:** Never subsample `NF-UNSW-NB15-v3` or `NF-ToN-IoT-v3` if they fit comfortably in memory; if subsampling is triggered on `NF-CSE-CIC-IDS2018-v3`, all baselines and GNNs in Stages 2–7 use the exact same subsampled canonical artifact.

---

## 5. End-to-End Pseudocode (Stage 1)

```text
ALGORITHM Stage1_DataFoundation(raw_path, dataset_id, K_list=[5, 10], max_flows=None, seed=42):

    // ---------------------------------------------------------
    // 1.1 Schema Normalisation & Target Encoding
    // ---------------------------------------------------------
    df <- ReadCSVOrParquet(raw_path)
    df.columns <- UpperStrip(df.columns)
    AssertSchemaComplete(df.columns, C_id, C_time, C_core, C_temp, C_target)
    df <- CastCanonicalTypes(df)

    y_bin <- df["LABEL"].astype(int8)
    attack_vocab <- ["Benign"] + SortAlphabetical(Unique(df["ATTACK"]) \ {"Benign"})
    y_multi <- MapToInt(df["ATTACK"], attack_vocab).astype(int16)

    // ---------------------------------------------------------
    // 1.2 Integrity Audit, Sanitisation & Exact Deduplication
    // ---------------------------------------------------------
    df[C_feat] <- ReplaceInfWithNaN(df[C_feat])
    df <- DropRowsWithNaN(df, subset = C_id U C_time U C_target)
    df, neg_counts <- ClipNegativePhysicalColumns(df, C_nonneg)
    df <- DropRowsExceedingMissingThreshold(df, cols = C_feat, max_na_frac = 0.20)

    N_valid <- Len(df)
    dedup_key <- C_id U C_time U C_feat U ["y_multi"]
    df <- DropExactDuplicates(df, subset = dedup_key, keep = "first")
    N_dedup <- Len(df)
    dup_rate <- 1.0 - (N_dedup / N_valid)

    // ---------------------------------------------------------
    // 1.3 Chronological Ordering (Deterministic)
    // ---------------------------------------------------------
    df <- SortAscending(df, by = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS",
                                  "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
                                  "L4_SRC_PORT", "L4_DST_PORT"])
    df["flow_id"] <- Arange(0, Len(df), dtype = int64)

    // Optional Scale Guard (Only if Len(df) > max_flows, e.g., CIC-IDS2018)
    IF max_flows IS NOT None AND Len(df) > max_flows:
        df <- StratifiedTimeBlockSubsample(df, max_flows, seed)
        df["flow_id"] <- Arange(0, Len(df), dtype = int64)

    N <- Len(df)

    // ---------------------------------------------------------
    // 1.4 Chronological Period Partitioning & 80/20 Val Splits
    // ---------------------------------------------------------
    periods_dict <- {}
    splits_dict  <- {}
    FOR K IN K_list:
        p_vec <- QuantileChronoPeriodsWithTimestampTieBreak(df["FLOW_START_MILLISECONDS"], K)
        s_vec <- Zeros(N, dtype = int8)  // 0 = train, 1 = val
        FOR p IN 1..K:
            idx_p <- Where(p_vec == p)   // already sorted chronologically
            cut   <- Floor(0.80 * Len(idx_p))
            s_vec[idx_p[cut:]] <- 1      // last 20% = time-ordered validation
        periods_dict[K] <- p_vec
        splits_dict[K]  <- s_vec

    // ---------------------------------------------------------
    // 1.5 Default IP Anonymisation & Ephemeral Port Collapsing
    // ---------------------------------------------------------
    salt_stream <- GenerateSecure256BitSalt(seed)
    all_ips     <- Unique(Concat(df["IPV4_SRC_ADDR"], df["IPV4_DST_ADDR"]))
    ip_to_node  <- MapContiguousIDs(HMAC_SHA256(salt_stream, all_ips))

    src_node_id <- Map(df["IPV4_SRC_ADDR"], ip_to_node).astype(int64)
    dst_node_id <- Map(df["IPV4_DST_ADDR"], ip_to_node).astype(int64)

    src_port_c  <- Where(df["L4_SRC_PORT"] >= 49152, -1, df["L4_SRC_PORT"])
    dst_port_c  <- Where(df["L4_DST_PORT"] >= 49152, -1, df["L4_DST_PORT"])
    src_ep_id, dst_ep_id <- MapContiguousEndpoints(src_node_id, src_port_c,
                                                   dst_node_id, dst_port_c)

    // Period-local IDs (for K=5 and K=10 strict reset controls)
    local_ids <- ComputePeriodLocalNodeIDs(df["IPV4_SRC_ADDR"], df["IPV4_DST_ADDR"],
                                           periods_dict, salt_stream)

    // Permanently purge raw IP strings
    DropColumns(df, ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"])

    // ---------------------------------------------------------
    // 1.6 Frozen Preprocessing & Feature Masks (Per K)
    // ---------------------------------------------------------
    X_raw <- df[C_feat].to_numpy(dtype = float32)   // Shape: (N, d_F1)

    FOR K IN K_list:
        train1_mask <- (periods_dict[K] == 1) AND (splits_dict[K] == 0)
        X_tr1       <- X_raw[train1_mask]           // Strictly Period 1 Train!

        // Fit imputer, skew list, robust scaler, and masks on X_tr1 ONLY
        medians      <- NanMedian(X_tr1, axis = 0)
        X_tr1_imp    <- ImputeWithValues(X_tr1, medians)
        skew_cols    <- FindSkewedColumns(X_tr1_imp, skew_thresh = 2.0, max_thresh = 100.0)
        U_tr1        <- ApplySignedLog(X_tr1_imp, skew_cols)
        q50, scale   <- FitRobustScalerWithStdFallback(U_tr1)

        // Feature Masks (F1, F2, F6, temp)
        m_F1   <- Ones(d_F1, dtype = bool)
        m_F2   <- FitVarAndCorrPruningMask(U_tr1, var_thresh = 1e-8, corr_thresh = 0.95)
        m_temp <- BooleanMaskOf(C_feat, in_set = C_temp)
        m_F6   <- NOT m_temp

        // Transform FULL stream using FROZEN Period-1 parameters
        X_imp    <- ImputeWithValues(X_raw, medians)
        U_all    <- ApplySignedLog(X_imp, skew_cols)
        X_scaled <- Clip((U_all - q50) / scale, -10.0, 10.0).astype(float32)

        // Class priors & weights on Period 1 Train
        priors_1, weights_1 <- ComputeClassPriorsAndWeights(y_multi[train1_mask])

        SaveBundle(dataset_id, K, X_scaled, X_imp, m_F1, m_F2, m_F6, m_temp,
                   medians, skew_cols, q50, scale, priors_1, weights_1)

    // ---------------------------------------------------------
    // 1.7 Save Shared Topology, Labels & Audit Report + Exit Gate
    // ---------------------------------------------------------
    SaveTopologyTable(dataset_id, flow_id, t_start, t_end, src_node_id, dst_node_id,
                      src_ep_id, dst_ep_id, dst_port_c, local_ids)
    SaveLabelsAndPeriods(dataset_id, y_bin, y_multi, attack_vocab, periods_dict, splits_dict)
    RunStage1ExitGateAssertions(dataset_id)
    RETURN manifest_path
```

---

## 6. Output Artifact Contract (Interface to Stages 2–7)

Every dataset produces an immutable directory under `artifacts/stage1/{dataset_id}/`. **Stages 2–7 must only read from this directory** and never touch raw CSVs.

```text
artifacts/stage1/{dataset_id}/
├── manifest.json                 # Exact shapes, feature names, class vocab, hashes, git commit
├── audit_report.json             # Row counts, dup_rate, NaN/neg stats, per-period class distribution
├── topology.parquet              # Graph construction columns (anonymised IDs, ports, timestamps)
├── labels_and_periods.parquet    # flow_id, y_bin, y_multi, period_K5, split_K5, period_K10, split_K10
├── X_raw_imputed_K5.npy          # Shape (N, d_F1), float32 — for Tree baselines (XGBoost/RF)
├── X_scaled_K5.npy               # Shape (N, d_F1), float32 — for MLP & GNNs
├── X_raw_imputed_K10.npy         # Shape (N, d_F1), float32
├── X_scaled_K10.npy              # Shape (N, d_F1), float32
├── preprocessor_K5.json          # Frozen medians, skew_cols, q50, scale, masks (F1/F2/F6/temp), priors
└── preprocessor_K10.json         # Same for K=10 cadence
```

### Exact Tensor & Table Contracts

| Artifact | Shape | Dtype | Guaranteed Invariants |
| :--- | :--- | :--- | :--- |
| `topology.parquet` | $(N, 10)$ | `int64` / `int32` | Row $i$ corresponds strictly to `flow_id` $= i$; sorted by `t_start_ms`; **zero raw IP strings** |
| `labels_and_periods.parquet` | $(N, 7)$ | `int64` / `int16` / `int8` | `y_multi == 0` $\iff$ `y_bin == 0`; `period_K*` $\in \{1,\dots,K\}$; `split_K*` $\in \{0, 1\}$ |
| `X_scaled_K*.npy` | $(N, d_{\text{F1}})$ | `float32` | Zero `NaN`, zero `Inf`, all values $\in [-10.0, +10.0]$; row-aligned with `flow_id` |
| `X_raw_imputed_K*.npy` | $(N, d_{\text{F1}})$ | `float32` | Zero `NaN`, zero `Inf`; unscaled for scale-invariant tree models in Stage 2 |
| `masks` (in `preprocessor_K*.json`) | $(d_{\text{F1}},)$ | `bool` | `m_F1`, `m_F2`, `m_F6`, `m_temp`; $\mathbf{m}_{\text{F6}} \oplus \mathbf{m}_{\text{temp}} = \mathbf{1}$ |

---

## 7. Automated Exit Gate (Verification Checklist Before Stage 2)

Stage 1 is marked **COMPLETE** only when all 7 automated unit checks pass and are logged in `audit_report.json`:

1. **No Raw Identifiers:** Assert no string IP columns or regex IP patterns exist anywhere in `topology.parquet`, `X_scaled_*.npy`, or `manifest.json`.
2. **Strict Monotonicity:** Assert `np.all(np.diff(t_start_ms) >= 0)`.
3. **Zero Timestamp Split Leakage:** Assert $\max(t_{\text{start}} \in \text{Period } p) < \min(t_{\text{start}} \in \text{Period } p+1)$ (or strict boundary tie-break satisfied), and $\max(t_{\text{start}} \in \mathcal{I}_p^{\text{train}}) \le \min(t_{\text{start}} \in \mathcal{I}_p^{\text{val}})$ for every $p$.
4. **Zero NaN/Inf:** Assert `np.isfinite(X_scaled).all()` and `np.isfinite(X_raw_imputed).all()`.
5. **Exact Row Alignment:** Assert `len(topology) == len(labels_and_periods) == X_scaled.shape[0] == N`.
6. **Mask Consistency:** Assert `d_F6 + sum(m_temp) == d_F1` and `sum(m_F2) > 0`.
7. **Period Class Audit:** Log the exact per-period class counts matrix $\mathbf{M}_K \in \mathbb{Z}_{\ge 0}^{K \times C}$ to verify which attack classes appear in Period 1 vs. emerge in later periods (directly informing Stage 4's `S1`/`S2`/`S3` scenario construction).
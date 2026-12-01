# Stage 6 Technical Guide: GNN Explanation Drift, $2 \times 2$ Decomposition & Reliability Audit (RQ4)

**Project:** Updating Graph-Based Intrusion Detectors Under Drift on NetFlow v3

**Document:** Stage 6 of 7 | **Status:** Pre-Implementation Specification (v1.0)

**Inputs:** Immutable Stage 1–5 artifacts (`artifacts/stage1..stage5/{dataset_id}/`), specifically Stage 4's `anchor_manifest.parquet`, `noise_floors.json`, `GraphPolicyEngine`, `xai_core`, and Stage 5's Tier-1 checkpoints (`model_p*.pt`, `policy_state_p*.pt`) & `Joint-Offline` references

**Outputs:** Noise-calibrated feature & structural drift trajectories, **$2 \times 2$ Weight-vs-Policy Drift Decomposition**, NetFlow v3 temporal attribution shift audit, asymmetric Attack-vs-Benign & flip-stratified (`CC`/`CW`/`WC`/`WW`) diagnostics, XAI reliability/faithfulness scores, label-free monitoring drift series, and **Stage 6 $\to$ Stage 7 Gating Verdicts** consumed by Stage 7.

---

## 1. Stage 6 Objectives, Consumed Contract & Scope Boundaries

Stage 6 directly answers **RQ4**: *Does GNN explanation drift across continual updates exceed empirical noise floors, is it driven primarily by **model weight updates** or **graph-update policy changes**, how does it differ between **Attack stability** and **Benign plasticity**, and does attribution shift onto NetFlow v3 temporal features?*

> **Scope Note on Custom Algorithms:** Custom continual-learning algorithms (`C1`–`C4`) are **not** trained in Stage 6 (they are gated and constructed in Stage 7). However, Stage 6 formally defines three reusable diagnostic algorithms upfront (Section 3) before the main execution pseudocode: the **$2 \times 2$ Weight-vs-Policy Decomposition Engine**, the **CLEX Dual-Reference & Flip-Stratified Drift Aggregator**, and the **XAI Reliability & Faithfulness Auditor**. Stage 6 also outputs the exact empirical prerequisite gates (`XAI_RELIABLE`, `DRIFT_ABOVE_NOISE`, `SILENT_DRIFT_DETECTED`) and label-free drift functions required by Stage 7.

### 1.1 Literature-Backed Scope Boundaries
* **Excluded (per Study Plan Section 3.2):** Raw `Gradient` $\times$ `Input` is omitted because Sundararajan et al. (2017) and Adebayo et al. (2018) establish that it violates sensitivity and completeness axioms satisfied by Integrated Gradients.
* **Retained Explainers:**
  1. **Integrated Gradients (`IG`):** Primary axiomatic feature-attribution operator.
  2. **`GNNExplainer`:** Primary structural attribution operator (edge masks + hop-share profiles).
  3. **Permutation / Occlusion:** Model-agnostic faithfulness reference and cross-explainer agreement benchmark.

### 1.2 Consumed Artifacts (Read-Only from Stages 1–5)

| Source | Artifact | Shape / Type | Stage 6 Usage |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `topology.parquet`, `X_scaled_K*.npy`, `preprocessor_K*.json` | $(N, 10)$, $(N, d_{\text{F1}})$, JSON | Flow features $\tilde{\mathbf{X}}$, feature names, and NetFlow v3 temporal group mask $\mathbf{m}_{\text{temp}}$ |
| **Stage 2** | `frozen_stage2_recipe.json`, `build_graph()` | JSON / Function | Frozen graph $G^*$, feature mask $F^*$, node config $N^*$, `prediction_unit` |
| **Stage 3** | `frozen_stage3_task.json` | JSON | Frozen `primary_task`, hop depth $L^*$, `anchor_unit` |
| **Stage 4** | `anchor_manifest.parquet`, `noise_floors.json`, `null_distributions_raw.parquet` | Parquet / JSON | Fixed `benign`, `attack_base`, `attack_emerging`, structural subset ($n_{\text{struct}} = 200$), unlabelled pool $\mathcal{U}_p$, Continuation-Null ($\tau_{95}^{\text{cont}}$) & Seed-Null ($\tau_{95}^{\text{seed}}$) ceilings |
| **Stage 4** | `GraphPolicyEngine`, `xai_core` | Shared Modules | `build_anchor_eval_graph()` for $2 \times 2$ graph state reconstruction; canonical IG, GNNExplainer, and 5 drift metrics |
| **Stage 5** | `stage5_manifest.json`, `checkpoints/tier1/{run_id}/` | JSON / `.pt` | All Period $p \in \{1, \dots, K\}$ model checkpoints `model_p{p}.pt`, policy states `policy_state_p{p}.pt`, and `Joint-Offline` CLEX reference runs |

---

## 2. Explainer Operators, Target-Logit Alignment & Tensor Shapes

To ensure Stage 6's drift measurements are bit-for-bit consistent with Stage 4's noise floors and mathematically immune to Scenario `S2` head expansion, Stage 6 defines two explicit differentiable scalar target functions.

### 2.1 Dual Differentiable Target Functions (`S2` Head-Expansion Safe)
Let $f_p$ have output logit vector $\mathbf{z}_i(f_p, G) \in \mathbb{R}^{C_p}$ for anchor $i$:

1. **Fixed-Class Target Logit (for Labelled Anchors $i \in \mathcal{A}$):**
   Every anchor $i \in \mathcal{A}$ evaluated across transition $p - 1 \to p$ satisfies $\text{origin\_period}(i) \le p - 1$, guaranteeing that its true origin class index $c_i$ satisfies $0 \le c_i < C_{p-1} \le C_p$. Attributions are computed with respect to the **fixed scalar logit** $g_{\text{cls}}(i; f_p, G) = z_{i, c_i}(f_p, G)$.
   * *Why fixed $c_i$ instead of $\arg\max$?* Evaluating the same output neuron $c_i$ isolates shifts in how the GNN reasons about class $c_i$, avoiding discontinuous jumps caused purely by label flips (which are tracked separately via Section 3.2's quadrant stratification).

2. **Label-Free Attack Log-Odds Margin (for Unlabelled Monitoring Flows $i \in \mathcal{U}_p$):**
   On unlabelled incoming traffic (needed for RQ5 and Stage 7's `C4 / DTUS+`), ground-truth class $c_i$ is unknown and the number of attack classes $C_p - 1$ grows over time in `S2`. Define the smooth, head-size-invariant **Binary Attack Log-Odds Margin**:
   $$g_{\text{lf}}(i; f_p, G) = \ln\!\left(\sum_{c = 1}^{C_p - 1} \exp\!\left(z_{i, c}(f_p, G)\right)\right) - z_{i, 0}(f_p, G) \in \mathbb{R}$$
   Because $g_{\text{lf}} = \operatorname{LogSumExp}_{c \ge 1}(z_{i, c}) - z_{i, 0}$, it is strictly differentiable, requires zero labels, and stays semantically aligned across $C_{p-1} \to C_p$ head expansions.

### 2.2 Explainer Operators & Exact Tensor Shapes

| Explainer | Mathematical Formulation | Subset / Scope | Output Tensor Shape & Dtype |
| :--- | :--- | :--- | :--- |
| **Integrated Gradients (`IG`)** | $\boldsymbol{\phi}^{\text{IG}}(i) = (\tilde{\mathbf{x}}_i - \mathbf{b}) \odot \frac{1}{m} \sum_{r=1}^{m} \nabla_{\tilde{\mathbf{x}}_i} g\!\left(\mathbf{b} + \frac{r}{m}(\tilde{\mathbf{x}}_i - \mathbf{b});\; f, G\right)$ with $m = 64$, baseline $\mathbf{b} = \boldsymbol{\mu}_{\text{benign}}^{(1)}$; L1-normalised to $\hat{\boldsymbol{\phi}}_i \in \Delta^{d_{F^*} - 1}$ | **All** active anchors $A$ ($\sim 1{,}000$–$1{,}400$) + unlabelled pool $\mathcal{U}_p$ ($1{,}000$) | `phi_ig`: $(A, d_{F^*})$ (`float32`); `psi_temp`: $(A,)$ (`float32`) |
| **`GNNExplainer`** | Optimises soft edge mask $\mathbf{m}_i = \sigma(\mathbf{M}_i) \in [0, 1]^{|\mathcal{E}_{L^*}(i)|}$ and feature mask $\mathbf{m}_{i}^{\text{feat}} \in [0, 1]^{d_{F^*}}$ on anchor $i$'s $L^*$-hop computation subgraph for $100$ epochs minimising: $$\mathcal{L}_{\text{GE}} = -\ln P_{f}\!\left(y = c_i \;\middle|\; \mathcal{G}_{L^*}(i) \odot \mathbf{m}_i\right) + \lambda_s \|\mathbf{m}_i\|_1 + \lambda_e H(\mathbf{m}_i)$$ | Stratified structural subset $\mathcal{A}_{\text{struct}}$ ($n_{\text{struct}} = 200$: $100$ attack + $100$ benign) | `top_edges`: $(200, k_e)$ (`int64` Stage 1 `flow_id`s, $k_e \in \{5, 10, 20\}$); `top_weights`: $(200, k_e)$ (`float32`); `hop_shares`: $(200, L^*)$ (`float32`) |
| **Permutation / Occlusion** | For each feature $j \in \{1, \dots, d_{F^*}\}$, average target-logit change over $R = 30$ random draws $\tilde{x}_{j}^{(r)}$ from Period-1 background pool: $$\phi_{i, j}^{\text{occ}} = \frac{1}{R} \sum_{r=1}^{R} \left|g(\tilde{\mathbf{x}}_i) - g\!\left(\tilde{\mathbf{x}}_{i, j \leftarrow \tilde{x}_j^{(r)}}\right)\right|$$ normalised to $\hat{\boldsymbol{\phi}}_i^{\text{occ}} \in \Delta^{d_{F^*} - 1}$ | $\mathcal{A}_{\text{struct}}$ ($n_{\text{struct}} = 200$) at audit periods $p \in \{1, \lceil K/2 \rceil, K\}$ | `phi_occ`: $(200, d_{F^*})$ (`float32`) |

> **Critical Graph-Alignment Rule for `GNNExplainer`:** Because graph policies `U2`, `U3`, and `U5` add or expire neighbour edges across periods, raw local edge indices inside $\mathcal{G}_{L^*}(i; G_{p-1})$ and $\mathcal{G}_{L^*}(i; G_p)$ do not match positionally. Every masked edge weight $m_{i, e}$ is therefore indexed strictly by its immutable **Stage 1 `flow_id`**. When computing L1 edge-mask shift between two states $A$ and $B$, take the union of `flow_id`s $\mathcal{U}_i = \mathcal{E}_{L^*}(i; A) \cup \mathcal{E}_{L^*}(i; B)$, zero-pad absent edges, normalise each mask to sum to $1$, and compute:
> $$D_{\text{struct}}^{L_1}(i; A, B) = \frac{1}{2} \sum_{e \in \mathcal{U}_i} \left|\hat{m}_{i, e}^{A} - \hat{m}_{i, e}^{B}\right| \in [0, 1]$$
> alongside Top-$k_e$ Jaccard dissimilarity $D_{\text{struct}}^{\text{jac}}$ and hop-share TV distance $D_{\text{struct}}^{\text{hop}}$ from Stage 4.

---

## 3. Core Diagnostic Algorithms (Defined Before Pipeline Pseudocode)

### 3.1 Algorithm 6A: $2 \times 2$ Weight-vs-Policy Drift Decomposition Engine
At every continual update step $p - 1 \to p$ ($p \in \{2, \dots, K\}$), two things change simultaneously: the GNN weights update ($f_{p-1} \to f_p$) and the graph-update policy mutates the neighbourhood context ($G_{p-1} \to G_p$). To decouple these two causes cleanly on every active fixed anchor $i \in \mathcal{A}_{\le p-1}$, evaluate all **four cells of the $2 \times 2$ factorial grid**:

| Cell | Model Weights | Graph Context (via `build_anchor_eval_graph`) | Attribution State | Meaning |
| :--- | :---: | :---: | :---: | :--- |
| **`(0, 0)`** | $f_{p-1}$ | $G_{p-1}^{U}$ | $\Phi_{00}(i)$ | Pre-update baseline |
| **`(1, 0)`** | $f_{p}$ | $G_{p-1}^{U}$ | $\Phi_{10}(i)$ | Counterfactual: **new weights on old graph** |
| **`(0, 1)`** | $f_{p-1}$ | $G_{p}^{U}$ | $\Phi_{01}(i)$ | Counterfactual: **old weights on new graph** |
| **`(1, 1)`** | $f_{p}$ | $G_{p}^{U}$ | $\Phi_{11}(i)$ | Post-update deployed state |

*(Note for Policy `U4`: The carried node-embedding table $\mathbf{M}_{p-1}$ vs. $\mathbf{M}_p$ is part of the policy state, so `policy_state_p{p-1}` carries $\mathbf{M}_{p-1}$ and `policy_state_p{p}` carries $\mathbf{M}_p$.)*

For any drift metric $D(\cdot, \cdot) \in \{D_{\text{feat}}^{L_1},\; D_{\text{feat}}^{\text{top-}k},\; D_{\text{feat}}^{\text{spear}},\; D_{\text{struct}}^{\text{jac}},\; D_{\text{struct}}^{L_1},\; D_{\text{struct}}^{\text{hop}},\; D_{\text{temp}}\}$:

1. **Direct One-Factor & Total Drift Components:**
   $$D_{\text{weight}}(i) = D\big(\Phi_{00}(i),\, \Phi_{10}(i)\big), \qquad D_{\text{policy}}(i) = D\big(\Phi_{00}(i),\, \Phi_{01}(i)\big), \qquad D_{\text{total}}(i) = D\big(\Phi_{00}(i),\, \Phi_{11}(i)\big)$$
2. **Non-Additive Weight–Policy Interaction Residual:**
   $$D_{\text{int}}(i) = D_{\text{total}}(i) - \Big(D_{\text{weight}}(i) + D_{\text{policy}}(i)\Big)$$
   *(Positive $D_{\text{int}}$ indicates compounding instability; negative $D_{\text{int}}$ indicates partial cancellation or sub-additivity via the triangle inequality.)*
3. **Order-Invariant Shapley Marginal Contributions & Dominance Share:**
   Because the effect of changing weights may depend on whether the graph already changed, also compute the exact symmetric two-path Shapley marginals:
   $$\tilde{D}_{\text{weight}}(i) = \frac{1}{2}\Big[D(\Phi_{00}, \Phi_{10}) + D(\Phi_{01}, \Phi_{11})\Big], \qquad \tilde{D}_{\text{policy}}(i) = \frac{1}{2}\Big[D(\Phi_{00}, \Phi_{01}) + D(\Phi_{10}, \Phi_{11})\Big]$$
   $$\omega_{\text{weight}}(i) = \frac{\tilde{D}_{\text{weight}}(i)}{\tilde{D}_{\text{weight}}(i) + \tilde{D}_{\text{policy}}(i) + 10^{-12}} \in [0, 1], \qquad \omega_{\text{policy}}(i) = 1 - \omega_{\text{weight}}(i)$$

```text
ALGORITHM Compute2x2Decomposition(model_prev, model_curr, state_prev, state_curr,
                                  policy_engine, A_active, A_struct_active, xai_cfg):
    // Reconstruct deterministic anchor-evaluation graphs for G_{p-1} and G_p
    G_prev <- policy_engine.build_anchor_eval_graph(A_active.flow_ids, state_prev)
    G_curr <- policy_engine.build_anchor_eval_graph(A_active.flow_ids, state_curr)

    // Evaluate the 4 factorial cells (caching Phi_11 to reuse as Phi_00 at next step p -> p+1!)
    Phi_00, preds_00 <- ExtractAllAttributions(model_prev, G_prev, A_active, A_struct_active, xai_cfg)
    Phi_10, preds_10 <- ExtractAllAttributions(model_curr, G_prev, A_active, A_struct_active, xai_cfg)
    Phi_01, preds_01 <- ExtractAllAttributions(model_prev, G_curr, A_active, A_struct_active, xai_cfg)
    Phi_11, preds_11 <- ExtractAllAttributions(model_curr, G_curr, A_active, A_struct_active, xai_cfg)

    // Compute per-anchor drift metrics across all 4 edges + diagonal of the 2x2 square
    results_2x2 <- {}
    FOR metric IN [D_feat_L1, D_feat_top10, D_feat_spear, D_struct_jac, D_struct_L1, D_struct_hop, D_temp]:
        d_w_dir  <- ComputeMetric(metric, Phi_00, Phi_10)    // Weight-induced (direct)
        d_p_dir  <- ComputeMetric(metric, Phi_00, Phi_01)    // Policy-induced (direct)
        d_tot    <- ComputeMetric(metric, Phi_00, Phi_11)    // Total observed drift
        d_w_alt  <- ComputeMetric(metric, Phi_01, Phi_11)    // Weight-induced on new graph
        d_p_alt  <- ComputeMetric(metric, Phi_10, Phi_11)    // Policy-induced on new weights

        d_w_shap <- 0.5 * (d_w_dir + d_w_alt)
        d_p_shap <- 0.5 * (d_p_dir + d_p_alt)
        w_share  <- d_w_shap / (d_w_shap + d_p_shap + 1e-12)

        results_2x2[metric] <- {
            "D_weight": d_w_dir, "D_policy": d_p_dir, "D_total": d_tot,
            "D_int": d_tot - (d_w_dir + d_p_dir),
            "D_weight_shap": d_w_shap, "D_policy_shap": d_p_shap,
            "omega_weight": w_share, "omega_policy": 1.0 - w_share
        }

    RETURN results_2x2, Phi_11, preds_00, preds_11
```

*(Compute Optimisation: Notice that $\Phi_{11}$ at transition $p - 1 \to p$ is bit-for-bit identical to $\Phi_{00}$ at transition $p \to p + 1$. Caching $\Phi_{11}$ eliminates $25\%$ of all IG and GNNExplainer passes automatically!)*

### 3.2 Algorithm 6B: CLEX Dual-Reference, Global-vs-Local, Asymmetric & Flip-Stratified Aggregator
Alongside stepwise drift ($p - 1 \to p$), Stage 6 computes **three additional reference comparisons** and **three operational stratifications** for every checkpoint $(f_p, G_p)$:

1. **Three Reference Comparisons (Extending CLEX to Continual GNNs):**
   * **Stepwise Local Drift:** $D_{\text{step}}(i, p) = D\big(\Phi_{p-1}(i),\, \Phi_p(i)\big)$.
   * **Cumulative Deployment Drift:** $D_{\text{cum}}(i, p) = D\big(\Phi_{q_0}(i),\, \Phi_p(i)\big)$ relative to anchor $i$'s origin period $q_0 = \text{origin\_period}(i)$.
   * **CLEX Offline Divergence:** $D_{\text{clex}}(i, p) = D\big(\Phi_p^{\text{joint}}(i),\, \Phi_p(i)\big)$ comparing the continual model's explanation directly against Stage 5's Period-$p$ **`Joint-Offline`** upper bound trained on all cumulative history up to period $p$.
2. **Global (Class-Profile) vs. Local (Per-Anchor) Drift:**
   For each active class $c \in \mathcal{Y}^{(p)}$, define its **Global Attribution Profile** as the class-mean attribution vector $\bar{\boldsymbol{\phi}}_{c, p} = \frac{1}{|\mathcal{A}_c|} \sum_{i \in \mathcal{A}_c} \hat{\boldsymbol{\phi}}_{i, p} \in \Delta^{d_{F^*} - 1}$, and measure Global Profile Drift:
   $$D_{\text{global}}(c; A, B) = \frac{1}{2} \left\|\bar{\boldsymbol{\phi}}_c^{A} - \bar{\boldsymbol{\phi}}_c^{B}\right\|_1$$
3. **Asymmetric Noise-Normalised Aggregation (Attack Stability vs. Benign Plasticity):**
   Normalise every local drift score against Stage 4's group-specific Continuation-Null ($\mu_{\text{cont}}, \sigma_{\text{cont}}, \tau_{95}^{\text{cont}}$) and Seed-Null ($\tau_{95}^{\text{seed}}$) ceilings separately for:
   * `attack_base` (old attacks — drift above $\tau_{95}^{\text{cont}}$ signals reasoning erosion),
   * `attack_emerging` (post-arrival stability in `S2`), and
   * `benign` (normal traffic — controlled drift tracks healthy benign plasticity).
   Report both mean $Z_{\text{cont}}$ and **Exceedance Rate**:
   $$\text{ER}_{\text{cont}}(g, p) = \frac{1}{|\mathcal{A}_g|} \sum_{i \in \mathcal{A}_g} \mathbb{I}\!\left(D_{\text{step}}(i, p) > \tau_{95}^{\text{cont}}(g)\right)$$
4. **Prediction-Flip Quadrant Stratification (`CC`, `CW`, `WC`, `WW`):**
   Classify every anchor transition $p - 1 \to p$ by correctness before and after the update:
   * **`CC` (Correct $\to$ Correct — Silent Drift):** Accuracy is preserved, yet explanations drifted! High `CC` drift above $\tau_{95}^{\text{cont}}$ is the exact empirical trigger for Stage 7's **`C3` (Attribution-Consistency Regulariser)**.
   * **`CW` (Correct $\to$ Wrong — Forgetting-Coupled Drift):** Measures whether forgetting events coincide with sharp attribution spikes.
   * **`WC` (Wrong $\to$ Correct — Recovery Drift)** and **`WW` (Wrong $\to$ Wrong — Persistent Error Drift)**.

### 3.3 Algorithm 6C: NetFlow v3 Temporal Attribution Shift & Shortcut Auditor
Ties the XAI analysis directly to NetFlow v3's distinguishing feature contribution ($\mathcal{C}_{\text{temp}}$):

1. **Signed NetFlow v3 Temporal Reliance Trajectory:**
   For every anchor $i$ at period $p$, compute total IG attribution mass placed on the v3 temporal feature group using Stage 1's projected mask $\mathbf{m}_{\text{temp}}^{*}$:
   $$\psi_{\text{temp}}(i, p) = \sum_{j = 1}^{d_{F^*}} m_{\text{temp}, j}^{*} \cdot \hat{\phi}_{i, j, p} \in [0, 1]$$
   Track the signed class-level shift from deployment period $q_0$ to period $p$:
   $$\Delta_{\text{signed}} \psi_{\text{temp}}(c, p) = \frac{1}{|\mathcal{A}_c|} \sum_{i \in \mathcal{A}_c} \Big(\psi_{\text{temp}}(i, p) - \psi_{\text{temp}}(i, q_0)\Big) \in [-1, 1]$$
   *Domain Interpretation:* $\Delta_{\text{signed}} \psi_{\text{temp}} > 0$ (significantly above noise floor) proves the GNN increasingly relies on fragile timing/inter-arrival/burstiness features under continual updates; $\Delta_{\text{signed}} \psi_{\text{temp}} < 0$ indicates retreat toward static volume/flag signatures. Also compute the **2×2 decomposition of $\Delta_{\text{signed}} \psi_{\text{temp}}$** to distinguish weight-driven vs. policy-driven temporal shifts.

2. **Residual Identifier / Proxy Shortcut Audit:**
   Define proxy-suspect features $\mathcal{C}_{\text{proxy}} \subseteq \mathcal{C}_{F^*}$ (e.g., `PROTOCOL`, `L7_PROTO`, host-degree structural node features if included in `N1`–`N3`). Compute the proxy attribution share $\psi_{\text{proxy}}(i, p) = \sum_{j \in \mathcal{C}_{\text{proxy}}} \hat{\phi}_{i, j, p}$ across periods $p = 1 \dots K$. Flag `SHORTCUT_WARNING` if $\bar{\psi}_{\text{proxy}}$ exceeds $0.50$ on any attack class or grows by $> +0.15$ across updates.

---

## 4. Comprehensive XAI Reliability & Validity Audit Suite

Conclusions in RQ4 and Stage 7 are restricted strictly to explainers that pass **four independent reliability checks** evaluated at Periods $p \in \{1, \lceil K/2 \rceil, K\}$ on $\mathcal{A}_{\text{struct}}$ ($n_{\text{struct}} = 200$):

### 4.1 Check 1: Faithfulness Curves (Deletion, Insertion, Comprehensiveness, Sufficiency)
For each anchor $i \in \mathcal{A}_{\text{struct}}$, let $P(i; \mathbf{x}, G) = \operatorname{softmax}\!\left(\mathbf{z}_i(f, G)\right)_{c_i}$ be the predicted probability of origin class $c_i$, and let $\pi_i$ be the descending ranking of features (for `IG` / `Occlusion`) or computation-subgraph edges (for `GNNExplainer`).

* **Deletion Curve ($\text{AUC}_{\text{del}}$, lower is better):** For masking fractions $q \in \{0.0, 0.05, 0.10, 0.20, 0.30, 0.50\}$, replace the top $\lfloor q \cdot d \rfloor$ ranked features with $\mathbf{b}_{\text{benign}}$ (or drop the top $\lfloor q \cdot |\mathcal{E}_{L^*}| \rfloor$ ranked edges from $\mathcal{G}_{L^*}(i)$), obtaining perturbed probability $P_{\text{del}}(i, q)$. Compute the trapezoidal area $\text{AUC}_{\text{del}}(i)$ over $q \in [0, 0.50]$.
* **Insertion Curve ($\text{AUC}_{\text{ins}}$, higher is better):** Start from baseline $\mathbf{b}_{\text{benign}}$ (or anchor self-edge only), insert top-$q$ features/edges, obtaining $P_{\text{ins}}(i, q)$ and trapezoidal area $\text{AUC}_{\text{ins}}(i)$.
* **Comprehensiveness & Sufficiency (at $k = 5$ and $k = 10$):**
  $$\text{Comp}_k(i) = P(i) - P_{\text{del}}\!\left(i, \text{Top-}k\right), \qquad \text{Suff}_k(i) = P(i) - P_{\text{ins}}\!\left(i, \text{Top-}k\right)$$
* **Random-Mask Control:** Compare every explainer against a **Random Ranking Baseline** (averaged over 5 random permutations). An explainer passes Faithfulness iff $\text{AUC}_{\text{del}}^{\text{exp}} < \text{AUC}_{\text{del}}^{\text{rand}}$ AND $\text{AUC}_{\text{ins}}^{\text{exp}} > \text{AUC}_{\text{ins}}^{\text{rand}}$ with paired Wilcoxon $p < 0.01$ and positive Cliff's $\delta$.

### 4.2 Check 2: Cascading Sanity Tests (Adebayo et al., 2018)
Executed on both Period-1 and Period-$K$ checkpoints for `IG` and `GNNExplainer`:
1. **Cascading Model-Parameter Randomisation:** Re-initialise weights from the top layer down (readout head $\to$ Layer $L^*$ $\to$ Layer $1$) and measure attribution rank correlation $\rho_{\text{Spearman}}(\hat{\boldsymbol{\phi}}_{\text{trained}}, \hat{\boldsymbol{\phi}}_{\text{rand}})$ and drift $D(\Phi_{\text{trained}}, \Phi_{\text{rand}})$.
2. **Data-Label Randomisation:** Train a control model $f_{\text{perm}}$ on Period 1 with randomly permuted flow labels; verify explanations diverge sharply from the real model ($D(\Phi_{\text{real}}, \Phi_{\text{perm}}) > \tau_{95}^{\text{seed}}$).
* **Pass Criterion:** Both parameter-randomisation and label-randomisation drift exceed $\tau_{95}^{\text{seed}}$ (confirming the explainer is not an input-only edge detector).

### 4.3 Check 3: Cross-Explainer Agreement
On $\mathcal{A}_{\text{struct}}$, compute pairwise rank agreement across all three explainers:
* **`IG` vs. `Permutation/Occlusion`:** Mean per-anchor Spearman $\rho(\hat{\boldsymbol{\phi}}_i^{\text{IG}}, \hat{\boldsymbol{\phi}}_i^{\text{occ}})$ and Top-$10$ Jaccard overlap.
* **`IG` vs. `GNNExplainer` Feature Mask:** Mean Spearman $\rho(\hat{\boldsymbol{\phi}}_i^{\text{IG}}, \hat{\mathbf{m}}_{i}^{\text{feat}})$.
* **Drift-Level Agreement:** Verify whether stepwise drift rankings across CL methods (`EWC`, `TWP`, `DER++`, `ER-GNN`) agree between `IG` and `Occlusion` (Kendall's $\tau_b$). If explainers disagree strongly ($\rho < 0.40$), restrict RQ4/Stage 7 conclusions strictly to the explainer with superior Faithfulness + Sanity scores and log `EXPLAINER_DISAGREEMENT_FLAG = True`.

### 4.4 Check 4: Continual IG Baseline & Step-Count Sensitivity
Verify that the qualitative ranking of continual methods and the $2 \times 2$ weight-vs-policy dominance share remain invariant across IG baselines $\{\text{zeros}, \text{train\_median}, \text{benign\_median}\}$ and integration steps $\{32, 64, 128\}$ on a stratified audit slice (top-3 CL methods $\times$ `U2`/`U3` in `S2`), requiring rank correlation $\tau_b \ge 0.80$.

---

## 5. Label-Free Unlabelled Drift Extraction (Handoff to Stage 7 `C4 / DTUS+`)

To prevent Stage 7 from re-running expensive gradient loops over Stage 5 checkpoints, Stage 6 extracts **label-free attribution drift** on Stage 4's unlabelled monitoring pool $\mathcal{U}_p$ ($n_{\text{mon}} = 1{,}000$ flows per period, zero ground-truth label access!) for every Tier-1 continual trajectory:

At period $p \in \{2, \dots, K\}$ (strictly **before** Period-$p$ weights are updated, matching real-time deployment):
1. Construct the incoming unlabelled streaming graph $G_p^{\text{eval}}$ using `policy_state_p{p-1}` + incoming unlabelled Period-$p$ edges (exact test-then-train inference state).
2. Compute label-free `IG` attributions $\hat{\boldsymbol{\phi}}_i^{\text{lf}}(p) \in \Delta^{d_{F^*} - 1}$ with respect to the binary log-odds margin $g_{\text{lf}}(i; f_{p-1}, G_p^{\text{eval}})$ for all $i \in \mathcal{U}_p$.
3. Compute the **Label-Free Global Distribution Shift** between incoming traffic $\mathcal{U}_p$ and the Period-$(p-1)$ reference monitoring pool $\mathcal{U}_{p-1}$:
   $$D_{\text{lf}}^{\text{global}}(p) = \frac{1}{2} \left\|\bar{\boldsymbol{\phi}}_{\mathcal{U}_p}^{\text{lf}} - \bar{\boldsymbol{\phi}}_{\mathcal{U}_{p-1}}^{\text{lf}}\right\|_1$$
4. Also compute **Label-Free Per-Flow Policy Drift** on incoming flows $i \in \mathcal{U}_p$ comparing current model $f_{p-1}$ vs. deployment anchor model $f_1$ (or comparing $G_p^{\text{eval}}$ against isolated self-edge context) and record summary quantiles (`mean`, `q50`, `q90`, `exceedance_rate_cont`) alongside mean prediction entropy $\bar{H}(\mathcal{U}_p)$ so Stage 7 can directly test whether label-free explanation drift beats prediction entropy in lead-lag forgetting prediction!

---

## 6. Compute-Tractable Execution Schedule & Stage 6 $\to$ Stage 7 Gates

### 6.1 Factorised XAI Execution Schedule
Evaluating IG on $1{,}200$ anchors takes $\sim 2$–$4$ seconds per checkpoint on a single GPU; GNNExplainer on $200$ anchors takes $\sim 45$–$90$ seconds per checkpoint. Stage 6 structures execution into **4 clean phases**:

| Phase | Target Scope (from Stage 5 Tier-1 Panel) | Explainers Run | Purpose |
| :--- | :--- | :--- | :--- |
| **Phase 6A: Reliability & Sanity Gate** | Period $1, \lceil K/2 \rceil, K$ checkpoints of `Naive-FT`, `Joint-Offline`, best Regularisation (`TWP`/`EWC`), best Replay (`DER++`/`ER-GNN`) under `U2` & `U3`($\text{TTL}^*$) in `S2` (3 seeds) | `IG`, `GNNExplainer`, `Occlusion`, Random-Mask, Sanity | Establishes `reliable_explainers`, faithfulness curves, cross-explainer agreement, baseline sensitivity |
| **Phase 6B: Full $2 \times 2$ Feature Drift & CLEX Panel** | **All** Stage 5 Tier-1 runs (`Frozen`, `Naive-FT`, `Joint-Offline`, best Reg, best Flow Replay, best Graph Replay $\times$ `U1`–`U5` $\times$ `S1`–`S3` at $K=5$, plus top-3 at $K=10$; **all 5 seeds**) | `IG` (cached $2 \times 2$ square) | Full feature drift, $2 \times 2$ weight-vs-policy shares, CLEX divergence, v3 temporal shift, flip-stratified (`CC`/`CW`/`WC`/`WW`) tables |
| **Phase 6C: Structural $2 \times 2$ Drift Panel** | `Frozen`, `Naive-FT`, `Joint-Offline`, best Flow Replay, best Graph Replay $\times$ `U1`, `U2`, `U3`($\text{TTL}^*$), `U4`, `U5` across `S1`, `S2`, `S3` ($K=5$; 3 seeds, 5 seeds for top CL method) | `GNNExplainer` on $\mathcal{A}_{\text{struct}}$ ($n = 200$) | Structural edge-mask & hop-share $2 \times 2$ decomposition (isolates how `U1`–`U5` reshape neighbourhood importance) |
| **Phase 6D: Label-Free Monitoring Extraction & Gates** | All Tier-1 trajectories in `S1`, `S2`, `S3` ($K=5$ and $K=10$, all 5 seeds) | Label-free `IG` ($g_{\text{lf}}$) + Prediction Entropy on $\mathcal{U}_p$ | Produces `unlabelled_monitoring_drift.parquet` and formal Stage 6 $\to$ Stage 7 decision gates |

### 6.2 Formal Stage 6 $\to$ Stage 7 Gating Verdicts (Pre-Registered Thresholds)
At exit, Stage 6 computes and writes four immutable gating flags to `stage6_manifest.json`:

1. **`XAI_RELIABLE`:** `True` for an explainer iff it passes **both** Faithfulness ($\text{AUC}_{\text{del}} < \text{AUC}_{\text{del}}^{\text{rand}}$ and $\text{AUC}_{\text{ins}} > \text{AUC}_{\text{ins}}^{\text{rand}}$ at $p < 0.01$) **and** Parameter/Label Randomisation Sanity ($D_{\text{sanity}} > \tau_{95}^{\text{seed}}$).
2. **`DRIFT_ABOVE_NOISE`:** `True` iff across continual methods (excluding `Frozen`), mean Attack-anchor stepwise or cumulative drift exceeds Stage 4's $\tau_{95}^{\text{cont}}$ with $95\%$ paired bootstrap $\text{CI}_{\text{lo}} > 0$ (and $\text{ER}_{\text{cont}} \ge 0.25$). *If `False`, Stage 7 automatically drops `C2`, `C3`, and `C4` and reports stable explanations as a clean negative finding.*
3. **`DOMINANT_DRIFT_SOURCE`:** Computed on the $2 \times 2$ Shapley share $\bar{\omega}_{\text{policy}}$ across non-frozen methods:
   * `POLICY_DOMINANT` if $\bar{\omega}_{\text{policy}} > 0.60$ ($\text{CI}_{\text{lo}} > 0.50$) $\implies$ strengthens `C1` (Topology-Aware Replay) and policy-aware updating.
   * `WEIGHT_DOMINANT` if $\bar{\omega}_{\text{weight}} > 0.60$ ($\text{CI}_{\text{lo}} > 0.50$) $\implies$ strengthens `C2` / `C3` (optimiser-level drift control).
   * `CO_DRIVEN` otherwise.
4. **`SILENT_DRIFT_DETECTED`:** `True` iff on **`CC` (Correct $\to$ Correct, unflipped)** Attack anchors, stepwise or cumulative drift exceeds $\tau_{95}^{\text{cont}}$ with $\text{CI}_{\text{lo}} > 0$ $\implies$ direct empirical prerequisite for Stage 7's `C3` (Attribution-Consistency Regulariser).

---

## 7. End-to-End Pseudocode (Stage 6)

```text
ALGORITHM Stage6_ExplanationDriftAndDecomposition(dataset_id):

    // ---------------------------------------------------------
    // 6.0 Load Immutable Stage 1-5 Artifacts & Shared Engines
    // ---------------------------------------------------------
    topo, labels, X_raw_K5, X_sc_K5, prep_K5    <- LoadStage1Artifacts(dataset_id, K=5)
    _, _, X_raw_K10, X_sc_K10, prep_K10         <- LoadStage1Artifacts(dataset_id, K=10)
    recipe                                      <- LoadStage2Recipe(dataset_id)
    task_cfg                                    <- LoadStage3Task(dataset_id)
    proto, anchors_df, noise_floors             <- LoadStage4XAIArtifacts(dataset_id)
    s5_manifest, tier1_runs                     <- LoadStage5Tier1Index(dataset_id)

    m_temp_F <- prep_K5.masks["m_temp"][prep_K5.masks[recipe.F]]
    b_benign <- proto.ig_default_baseline       // Frozen Period-1 benign median
    xai_cfg  <- {baseline: b_benign, ig_steps: 64, m_temp: m_temp_F,
                 ge_epochs: 100, ge_top_k: [5, 10, 20], occ_repeats: 30}

    // ---------------------------------------------------------
    // 6.1 Phase 6A: XAI Reliability, Faithfulness, Sanity & Agreement
    // ---------------------------------------------------------
    audit_runs <- SelectPhase6AReliabilityRuns(tier1_runs, s5_manifest)
    reliability_records <- []
    FOR run IN audit_runs:
        policy_eng <- InitPolicyEngineForRun(run, topo, X_raw, X_sc, prep, recipe, proto)
        A_struct   <- FilterAnchors(anchors_df, run.K, run.S, struct_only=True)

        FOR p IN [1, Ceil(run.K / 2), run.K]:
            model_p, state_p <- LoadTier1Snapshot(run.run_id, p)
            G_p <- policy_eng.build_anchor_eval_graph(A_struct.flow_ids, state_p)

            // Extract IG, GNNExplainer, and Model-Agnostic Occlusion
            Phi_ig  <- ComputeIG(model_p, G_p, A_struct, xai_cfg)
            Phi_ge  <- ComputeGNNExplainer(model_p, G_p, A_struct, xai_cfg)
            Phi_occ <- ComputePermutationOcclusion(model_p, G_p, A_struct, xai_cfg)

            // Faithfulness (Deletion/Insertion AUC, Comp/Suff vs Random Control)
            faith <- EvaluateFaithfulnessVsRandom(model_p, G_p, A_struct, Phi_ig, Phi_ge, Phi_occ, xai_cfg)
            // Cross-Explainer Rank Agreement
            agree <- EvaluateCrossExplainerAgreement(Phi_ig, Phi_ge, Phi_occ)
            // Cascading Parameter Randomisation & Label-Permuted Control Sanity
            sanity <- EvaluateSanityChecks(model_p, G_p, A_struct, Phi_ig, Phi_ge, noise_floors, xai_cfg)

            reliability_records.Append({run_id: run.run_id, p: p, faith, agree, sanity})

    ig_sens <- EvaluateContinualIGBaselineSensitivity(audit_runs[:3], anchors_df, xai_cfg)
    reliable_explainers <- ApplyReliabilityGate(reliability_records, ig_sens)

    // ---------------------------------------------------------
    // 6.2 Pre-Compute CLEX Offline Reference Attributions (Joint-Offline)
    // ---------------------------------------------------------
    joint_attr_cache <- {}     // Keyed by (K, S, seed, p) -> Phi_joint
    FOR run IN FilterRuns(tier1_runs, method="Joint-Offline"):
        policy_eng <- InitPolicyEngineForRun(run, ...)
        FOR p IN 1..run.K:
            A_act      <- FilterActiveAnchorsUpToPeriod(anchors_df, run.K, run.S, max_origin_p=p)
            A_str_act  <- FilterStructSubset(A_act)
            model_j, state_j <- LoadTier1Snapshot(run.run_id, p)
            G_j <- policy_eng.build_anchor_eval_graph(A_act.flow_ids, state_j)
            joint_attr_cache[(run.K, run.S, run.seed, p)] <- ExtractAllAttributions(
                model_j, G_j, A_act, A_str_act, xai_cfg, run_ge=IsInPhase6C(run)
            )

    // ---------------------------------------------------------
    // 6.3 Phases 6B & 6C: Full 2x2 Decomposition, CLEX Drift & v3 Shift
    // ---------------------------------------------------------
    anchor_drift_rows <- []
    global_drift_rows <- []
    unlabelled_rows   <- []

    FOR run IN tier1_runs:
        policy_eng <- InitPolicyEngineForRun(run, ...)
        run_ge     <- IsInPhase6CStructuralPanel(run, s5_manifest)

        // Period 1 baseline attributions (and origin-period cache for cumulative drift)
        model_prev, state_prev <- LoadTier1Snapshot(run.run_id, p=1)
        A_p1     <- FilterActiveAnchorsUpToPeriod(anchors_df, run.K, run.S, max_origin_p=1)
        G_p1     <- policy_eng.build_anchor_eval_graph(A_p1.flow_ids, state_prev)
        Phi_prev, preds_prev <- ExtractAllAttributions(model_prev, G_p1, A_p1, FilterStructSubset(A_p1),
                                                       xai_cfg, run_ge=run_ge)
        origin_attr_cache <- MapByAnchorID(A_p1, Phi_prev)

        // Period-1 unlabelled monitoring baseline (Phase 6D)
        U_prev <- FilterUnlabelledPool(anchors_df, run.K, run.S, period_p=1)
        Phi_lf_prev <- ComputeLabelFreeIG(model_prev, G_p1_unlab, U_prev, xai_cfg)

        FOR p IN 2..run.K:
            model_curr, state_curr <- LoadTier1Snapshot(run.run_id, p)

            // --- Phase 6D: Label-Free Monitoring Drift on Unseen Incoming U_p ---
            U_curr <- FilterUnlabelledPool(anchors_df, run.K, run.S, period_p=p)
            G_eval_u <- policy_eng.build_streaming_eval_graph(p, U_curr.flow_ids, prev_state=state_prev)
            Phi_lf_curr, ent_curr <- ComputeLabelFreeIGAndEntropy(model_prev, G_eval_u, U_curr, xai_cfg)
            lf_summary <- ComputeLabelFreeDriftSummary(Phi_lf_prev, Phi_lf_curr, ent_curr, noise_floors)
            unlabelled_rows.Append({run_id: run.run_id, p: p, lf_summary...})
            Phi_lf_prev <- Phi_lf_curr

            // --- Phases 6B & 6C: 2x2 Decomposition on Anchors Active Since <= p-1 ---
            A_act     <- FilterActiveAnchorsUpToPeriod(anchors_df, run.K, run.S, max_origin_p=p-1)
            A_str_act <- FilterStructSubset(A_act)

            res_2x2, Phi_curr, p_00, p_11 <- Compute2x2Decomposition(
                model_prev, model_curr, state_prev, state_curr,
                policy_eng, A_act, A_str_act, xai_cfg,
                cached_Phi_00=Phi_prev, run_ge=run_ge
            )

            // Reference Comparisons: Cumulative (vs origin q0) & CLEX (vs Joint-Offline p)
            Phi_joint_p <- SliceByAnchorID(joint_attr_cache[(run.K, run.S, run.seed, p)], A_act)
            D_cum  <- ComputeAllDriftMetrics(SliceByAnchorID(origin_attr_cache, A_act), Phi_curr)
            D_clex <- ComputeAllDriftMetrics(Phi_joint_p, Phi_curr)

            // Flip-Quadrant Stratification (CC / CW / WC / WW) & Noise Normalisation
            quadrants  <- ClassifyFlipQuadrants(p_00, p_11, A_act.y_multi)
            z_scores   <- NormaliseAgainstNoiseFloors(res_2x2, D_cum, D_clex, A_act, noise_floors)

            // NetFlow v3 Signed Temporal Shift & Residual Shortcut Audit
            v3_shift   <- ComputeSignedTemporalShift(origin_attr_cache, Phi_curr, A_act, m_temp_F)
            shortcut   <- ComputeProxyShortcutShare(Phi_curr, A_act, proxy_feature_mask)

            AppendPerAnchorRows(anchor_drift_rows, run, p, A_act, res_2x2, D_cum, D_clex,
                                quadrants, z_scores, v3_shift, shortcut)
            AppendGlobalProfileRows(global_drift_rows, run, p, A_act, Phi_prev, Phi_curr, Phi_joint_p)

            // Register newly arrived S2 emerging anchors (origin_period == p) for next step p -> p+1
            A_new <- FilterAnchorsByExactOrigin(anchors_df, run.K, run.S, origin_p=p)
            IF Len(A_new) > 0:
                G_curr_new <- policy_eng.build_anchor_eval_graph(A_new.flow_ids, state_curr)
                Phi_new, _ <- ExtractAllAttributions(model_curr, G_curr_new, A_new, FilterStructSubset(A_new),
                                                     xai_cfg, run_ge=run_ge)
                origin_attr_cache.Update(MapByAnchorID(A_new, Phi_new))
                Phi_curr <- MergeAttributions(Phi_curr, Phi_new)

            model_prev, state_prev, Phi_prev <- model_curr, state_curr, Phi_curr

    // ---------------------------------------------------------
    // 6.4 Compute Statistical Tables, Stage 6->7 Gates & Exit Gate
    // ---------------------------------------------------------
    decomp_summary <- Aggregate2x2AndAsymmetricStats(anchor_drift_rows, global_drift_rows)
    stage6_gates   <- EvaluateStage6ToStage7Gates(decomp_summary, reliability_records, noise_floors)

    SaveStage6Artifacts(dataset_id, stage6_gates, reliability_records, decomp_summary,
                        anchor_drift_rows, global_drift_rows, unlabelled_rows)
    RunStage6ExitGateAssertions(dataset_id)
    RETURN stage6_gates
```

---

## 8. Output Artifact Contract & Reusable Library Interfaces (Interface to Stage 7)

Every dataset writes an immutable directory under `artifacts/stage6/{dataset_id}/`. Stage 7 consumes these files directly—alongside Stage 5's forgetting matrices—to evaluate RQ5 and decide which of `C1`–`C4` to build.

```text
artifacts/stage6/{dataset_id}/
├── stage6_manifest.json               # Formal Stage 6->7 gating verdicts & summary stats
├── xai_reliability_report.json        # Faithfulness curves, Sanity tests, Agreement, IG sensitivity, Shortcut audit
├── drift_2x2_summary.parquet          # Aggregated Weight vs. Policy vs. Total vs. Shapley shares + CIs
├── anchor_drift_trajectories.parquet  # Per-(run_id, p, anchor_id) drift, Z_cont, quadrant (CC/CW/WC/WW), psi_temp
├── global_class_drift.parquet         # Class-level profile drift & signed NetFlow v3 temporal trajectories
├── unlabelled_monitoring_drift.parquet# Per-(run_id, p) label-free IG drift & entropy on U_p (for Stage 7 C4)
└── raw_attributions_cache/            # Compressed float16 IG & GNNExplainer top-k masks for top runs (reproducibility)
```

### 8.1 Canonical `stage6_manifest.json` Schema (Read Directly by Stage 7)
```json
{
  "dataset_id": "unsw_v3",
  "reliable_explainers": {
    "IG": true,
    "GNNExplainer": true,
    "Occlusion": true,
    "primary_feature_explainer": "IG",
    "explainer_disagreement_flag": false
  },
  "drift_above_noise_gate": {
    "triggered": true,
    "mean_attack_z_cont": 4.2,
    "attack_exceedance_rate_cont": 0.68,
    "ci_excess_over_cont": [0.04, 0.09]
  },
  "dominant_drift_source": {
    "verdict": "POLICY_DOMINANT | WEIGHT_DOMINANT | CO_DRIVEN",
    "mean_omega_policy_feat": 0.42,
    "mean_omega_policy_struct": 0.71,
    "ci_omega_policy_struct": [0.64, 0.78]
  },
  "silent_drift_detected": {
    "triggered": true,
    "cc_attack_mean_z_cont": 2.9,
    "cc_attack_exceedance_rate": 0.44
  },
  "v3_temporal_shift_summary": {
    "mean_signed_delta_psi_temp_attack": 0.08,
    "mean_signed_delta_psi_temp_benign": -0.02,
    "shortcut_warning": false
  }
}
```

### 8.2 Exact Tensor & Table Contracts for Stage 7 Joins

| Artifact | Primary Join Keys | Key Columns Consumed by Stage 7 |
| :--- | :--- | :--- |
| `anchor_drift_trajectories.parquet` | `(run_id, period_p, anchor_id, flow_id)` | `D_total_L1`, `D_weight_L1`, `D_policy_L1`, `D_clex_L1`, `Z_cont`, `quadrant`, `anchor_group`, `y_multi`, `psi_temp` — joined with Stage 5 `retro_forgetting_matrices.npz` for `C2` & `C3` trigger testing |
| `unlabelled_monitoring_drift.parquet` | `(run_id, period_p)` | `D_lf_global_L1`, `D_lf_mean_L1`, `D_lf_q90_L1`, `lf_exceedance_rate`, `mean_entropy` — joined with Stage 5 `online_trajectories.parquet` for RQ5 lead-lag forgetting prediction & `C4` trigger testing |

### 8.3 Reusable Library Interfaces Exported to Stage 7
Stage 6 extends `xai_core` with two production-ready functions imported directly by Stage 7's custom algorithms (`C2`, `C3`, `C4`):
1. **`compute_label_free_flow_drift(model_prev, model_ref, G_eval, candidate_flow_ids, xai_cfg) -> ndarray[float32]`:** Returns a per-flow label-free drift acquisition vector of shape $(M,)$ that plugs directly into Stage 4's `select_budgeted_indices()` for `C4 / DTUS+` under a $5\%$ SOC label budget.
2. **`compute_differentiable_anchor_attributions(model, G_p, anchor_batch) -> Tensor`:** Fast, differentiable single-pass Input-Gradient / 8-step IG operator supporting second-order backpropagation for Stage 7's `C3` (Attribution-Consistency Regulariser) without OOM.

---

## 9. Automated Exit Gate (Verification Checklist Before Stage 7)

Stage 6 is marked **COMPLETE** only when all 9 automated assertions pass:

1. **Exact `Frozen` Weight-Drift Zero Invariant:** Assert that across every `Frozen` (`M01`) Tier-1 trajectory and every period $p \in \{2, \dots, K\}$, $2 \times 2$ weight-induced drift satisfies $\max_i D_{\text{weight}}(i) < 10^{-6}$ and $\max_i |D_{\text{total}}(i) - D_{\text{policy}}(i)| < 10^{-6}$.
2. **Exact `U1` Policy-Drift Zero Invariant (Isolated Probes):** For `U1` (local-ID stateless reset), verify that for Period-1 anchors evaluated across $p = 2 \to 3$ (both isolated probe states), $\max_i D_{\text{policy}}(i) < 10^{-6}$.
3. **2×2 Cache Equivalence Verification:** Unit-test on one full trajectory that cached $\Phi_{11}(p-1 \to p)$ matches freshly recomputed $\Phi_{00}(p \to p+1)$ within $< 10^{-6}$ (zero silent caching bugs).
4. **Scenario `S2` Target-Logit Bounds Integrity:** Assert that every anchor evaluated at transition $p - 1 \to p$ satisfies `origin_period <= p - 1` and `y_multi < model_prev.num_classes`, with zero out-of-bounds class lookups.
5. **Simplex & Finite Attribution Integrity:** Assert zero `NaN`/`Inf` across all IG, GNNExplainer, Occlusion, and label-free drift tensors, and verify $\left|\sum_j \hat{\phi}_{i, j} - 1.0\right| < 10^{-5}$ for every non-zero attribution vector.
6. **GNNExplainer `flow_id` Alignment Check:** Assert $100\%$ of edge IDs stored in `top_edges` exist in Stage 1's canonical `topology.parquet` `flow_id` column and belong strictly to periods $\le p$ (zero future-edge leakage).
7. **Noise-Floor Metric Parity:** Unit-test `ComputeAllDriftMetrics()` on two Stage 4 `null_checkpoints` and assert the output reproduces Stage 4's stored `Seed-Null` values within $< 10^{-5}$ (proving zero drift-formula divergence between Stages 4 and 6).
8. **Zero Ground-Truth Leakage in Label-Free Monitoring:** Unit-test `ComputeLabelFreeIGAndEntropy()` by replacing `labels` with random integers and asserting `unlabelled_monitoring_drift.parquet` values are bit-for-bit unchanged.
9. **Manifest & Gate Completeness:** Assert `stage6_manifest.json` validates cleanly against Section 8.1 and explicitly populates all four Stage 6 $\to$ Stage 7 gates (`reliable_explainers`, `drift_above_noise_gate`, `dominant_drift_source`, `silent_drift_detected`).
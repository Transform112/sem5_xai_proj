# Stage 7 Technical Guide: Drift Signal Utility, Custom Algorithms C1–C4 & Replication (RQ5)

**Project:** Updating Graph-Based Intrusion Detectors Under Drift on NetFlow v3

**Document:** Stage 7 of 7 | **Status:** Pre-Implementation Specification (v1.0)

**Inputs:** Immutable Stage 1–6 artifacts (`artifacts/stage1..stage6/{dataset_id}/`), specifically Stage 5's `stage5_manifest.json`, `c1_trigger_audit.json`, `online_trajectories.parquet`, `retro_forgetting_matrices.npz`, `ReplayBufferManager`, `ContinualUpdateStep`, and Stage 6's `stage6_manifest.json`, `anchor_drift_trajectories.parquet`, `unlabelled_monitoring_drift.parquet`, `compute_label_free_flow_drift()`, and `compute_differentiable_anchor_attributions()`

**Outputs:** RQ5 lead-lag and predictive-validity proof tables, triggered custom algorithms (`C1`–`C4` + `C-Combo`) benchmarked against Stage 5 winners under equalised budgets, frozen-protocol generalisation report on `NF-ToN-IoT-v3`, final paper-case synthesis (`BEST` / `MIXED` / `CAUTIONARY`), and publication-ready LaTeX/CSV artifacts.

---

## 1. Stage 7 Objectives, Consumed Contract & Strict Evidence-Gated Design

Stage 7 directly answers **RQ5**: *Does explanation drift predict forgetting early enough to schedule updates and prioritise scarce ($5\%$–$20\%$) SOC analyst labels, and do custom drift- or topology-aware continual algorithms (`C1`–`C4`) outperform established continual-learning and uncertainty-sampling baselines once built strictly where empirical triggers fire?*

Stage 7 enforces **zero post-hoc algorithm engineering**:
1. **Phase 7A (RQ5 Signal Validation & Trigger Evaluation):** Evaluates purely observational predictive validity on Stage 5 + Stage 6 logs—explicitly controlling for prediction flips and prediction confidence/entropy—to compute formal boolean triggers for `C2`, `C3`, and `C4` (alongside Stage 5's `C1` trigger).
2. **Phase 7B (Triggered Custom Algorithms `C1`–`C4`):** Implements and benchmarks **only** the custom algorithms whose pre-registered triggers fire, plugging directly into Stage 5's `ReplayBufferManager` and `ContinualUpdateStep` so every comparison uses identical graph splits, memory budgets $B$, label budgets $b$, and seeds.
3. **Phase 7C (Held-Out Replication on `NF-ToN-IoT-v3`):** Runs the fully frozen Stages 1–7 pipeline on `ton_iot_v3` without re-tuning protocol thresholds, testing cross-dataset generalisation on IoT traffic topology.
4. **Phase 7D (Final Synthesis & Publication Bundle):** Classifies empirical results into the pre-registered paper case (`BEST`, `MIXED`, or `CAUTIONARY`) and compiles reproducible tables and figure bundles.

### 1.1 Consumed Artifacts (Read-Only from Stages 1–6)

| Source | Artifact | Shape / Type | Stage 7 Usage |
| :--- | :--- | :--- | :--- |
| **Stage 1–3** | `topology.parquet`, `labels_and_periods.parquet`, `X_scaled_K*.npy`, `frozen_stage2_recipe.json`, `frozen_stage3_task.json` | Parquet / `.npy` / JSON | Canonical stream features, frozen graph $G^*, F^*, N^*$, frozen task & hop depth $L^*$ |
| **Stage 4** | `protocol_config.json`, `scenario_streams_K*.npz`, `label_budget_masks_K*.npz`, `frozen_stage4_hyperparams.json`, `anchor_manifest.parquet`, `noise_floors.json`, `GraphPolicyEngine`, `select_budgeted_indices()` | JSON / NPZ / Modules | Frozen hyper-parameters, scenario streams `S1`–`S3`, noise-floor ceilings ($\tau_{95}^{\text{cont}}$, $\tau_{95}^{\text{seed}}$), `U1`–`U5` engine, budget allocator interface |
| **Stage 5** | `stage5_manifest.json`, `c1_trigger_audit.json`, `continual_results_summary.parquet`, `online_trajectories.parquet`, `retro_forgetting_matrices.npz`, `ReplayBufferManager`, `ContinualUpdateStep` | JSON / Parquet / NPZ / Classes | Best baseline references (`ER-GNN`, `DER++`, `Entropy` sampling, `Frozen`), forgetting matrices $\mathbf{R}$, `C1` trigger verdict, pluggable CL hooks |
| **Stage 6** | `stage6_manifest.json`, `anchor_drift_trajectories.parquet`, `unlabelled_monitoring_drift.parquet`, `compute_label_free_flow_drift()`, `compute_differentiable_anchor_attributions()` | JSON / Parquet / Functions | Gating verdicts (`XAI_RELIABLE`, `DRIFT_ABOVE_NOISE`, `DOMINANT_DRIFT_SOURCE`, `SILENT_DRIFT_DETECTED`), anchor/unlabelled drift tables, fast differentiable & label-free drift hooks |

---

## 2. Phase 7A: RQ5 Signal Utility Validation & Pre-Registered Trigger Matrix

Before building any custom algorithm, Phase 7A performs three controlled statistical tests joining Stage 5's performance/forgetting trajectories with Stage 6's explanation-drift logs.

### 2.1 Test 7A-1: Per-Anchor Drift-to-Later-Forgetting Predictive Validity (Gating `C2` & `C3`)
For every non-frozen Tier-1 trajectory in `S1`, `S2`, and `S3` ($K \in \{5, 10\}$) and every historical Attack anchor $i \in \mathcal{A}_{\text{atk}}$ that is **correctly classified at period $p$** ($\hat{y}_{i, p} = y_i$), define:
* **Current Explanation Drift Signal:** $d_{i, p} = D_{\text{total}}^{L_1}(i;\, p-1 \to p)$ (from `anchor_drift_trajectories.parquet`).
* **Confidence / Uncertainty Confounder Control:** Predictive margin $m_{i, p} = p_{i, y_i}^{(p)} - \max_{c \ne y_i} p_{i, c}^{(p)}$ and entropy $H_{i, p}$ at period $p$.
* **Future Forgetting Event Indicator (Lead Horizon $\Delta p = 1$ and Any-Future $\Delta p \ge 1$):**
  $$F_{i, p+1} = \mathbb{I}\!\left(\hat{y}_{i, p+1} \ne y_i \;\middle|\; \hat{y}_{i, p} = y_i\right) \in \{0, 1\}, \qquad F_{i, >p} = \mathbb{I}\!\left(\exists q > p : \hat{y}_{i, q} \ne y_i \;\middle|\; \hat{y}_{i, p} = y_i\right)$$

Evaluate whether $d_{i, p}$ predicts future forgetting **beyond confidence/entropy**:
1. **Partial Rank Correlation:** Compute partial Spearman correlation $\rho_{\text{partial}}(d_{i, p},\, F_{i, p+1} \mid H_{i, p}, m_{i, p})$ and event-prediction $\text{AUROC}(d_{i, p} \to F_{i, p+1})$.
2. **Incremental Logistic Likelihood-Ratio Test:** Compare nested logistic models on currently-correct Attack anchors:
   $$\mathcal{M}_0: \operatorname{logit} P(F_{i, p+1} = 1) = \beta_0 + \beta_1 H_{i, p} + \beta_2 m_{i, p}$$
   $$\mathcal{M}_1: \operatorname{logit} P(F_{i, p+1} = 1) = \beta_0 + \beta_1 H_{i, p} + \beta_2 m_{i, p} + \beta_3 d_{i, p}$$
   Compute likelihood-ratio $p$-value $p_{\text{LR}}$ and AUROC gain $\Delta \text{AUROC} = \text{AUROC}(\mathcal{M}_1) - \text{AUROC}(\mathcal{M}_0)$ via paired bootstrap ($B = 1000$).
* **Positive Predictive Signal:** Declared iff $\beta_3 > 0$, $p_{\text{LR}} < 0.01$ (Holm-corrected), and $\text{CI}_{\text{lo}}(\Delta \text{AUROC}) > 0$.

### 2.2 Test 7A-2: Label-Free Lead-Lag Prediction of Online F1 Drops (Gating `C4a`)
Joins Stage 6's `unlabelled_monitoring_drift.parquet` with Stage 5's `online_trajectories.parquet` across all Tier-1 runs (especially $K = 10$ fine-cadence streams and `Frozen` / `Naive-FT` / `Replay` runs where F1 drops occur).

Let $s_p^{\text{drift}} = D_{\text{lf}}^{\text{global}}(p)$ (and $s_p^{\text{q90}} = D_{\text{lf}}^{\text{q90}}(p)$) denote label-free attribution drift measured on incoming unlabelled traffic $\mathcal{U}_p$ at period $p$, let $s_p^{\text{ent}} = \bar{H}(\mathcal{U}_p)$ be the label-free prediction-entropy control, and define the future online Macro-F1 degradation at lag $\ell \in \{0, 1, 2\}$:

$$\Delta \text{F1}_{p+\ell} = \text{MacroF1}_{p+\ell-1}^{\text{online}} - \text{MacroF1}_{p+\ell}^{\text{online}}, \qquad E_{p+\ell}^{\text{drop}} = \mathbb{I}\!\left(\Delta \text{F1}_{p+\ell} \ge \delta_{\text{drop}}\right)$$

with pre-registered operational drop threshold $\delta_{\text{drop}} = 0.05$ (and sensitivity check at $\delta_{\text{drop}} \in \{0.03, 0.08\}$).

Compute:
1. **Cross-Correlation Function at Lead $\ell = 1$:** $\rho_{\text{lead}}(\ell = 1) = \operatorname{Spearman}\!\left(s_p^{\text{drift}},\; \Delta \text{F1}_{p+1}\right)$ vs. $\operatorname{Spearman}\!\left(s_p^{\text{ent}},\; \Delta \text{F1}_{p+1}\right)$.
2. **Early-Warning Drop Detection ($\ell = 1$):** Compute $\text{AUPRC}_{\text{drop}}$ and $\text{AUROC}_{\text{drop}}$ predicting $E_{p+1}^{\text{drop}}$ from $s_p^{\text{drift}}$ vs. $s_p^{\text{ent}}$, plus **Mean Lead Time** (periods elapsed between first threshold crossing $s_p^{\text{drift}} > \tau_{\text{sched}}$ and the F1 drop event).
* **Lead-Signal Criterion:** Passes iff $\text{AUROC}_{\text{drop}}(s_p^{\text{drift}} \to E_{p+1}^{\text{drop}}) \ge 0.65$ with $95\%$ bootstrap $\text{CI}_{\text{lo}} > 0.50$, and either outperforms $s_p^{\text{ent}}$ or improves combined detection when paired with $s_p^{\text{ent}}$.

### 2.3 Test 7A-3: Consolidated Master Trigger Matrix for `C1`–`C4`
Every custom algorithm has an explicit, deterministic boolean gate evaluated automatically from Stages 5, 6, and Phase 7A:

| Algorithm | Prerequisite Gates (Stages 5 & 6) | Empirical Signal Trigger | Action if Trigger is `False` |
| :--- | :--- | :--- | :--- |
| **`C1` (`TAR`)** | Stage 5 completed | `s5_manifest.c1_trigger_verdict.triggered == True` **OR** `s6_manifest.dominant_drift_source.verdict == "POLICY_DOMINANT"` | Skip `C1`; document flow-level replay suffices |
| **`C2` (`XGR`)** | `s6.reliable_explainers.IG == True` **AND** `s6.drift_above_noise_gate.triggered == True` | **Test 7A-1 Positive:** Per-anchor drift predicts later attack forgetting beyond confidence/entropy ($\beta_3 > 0$, $p_{\text{LR}} < 0.01$, $\text{CI}_{\text{lo}}(\Delta \text{AUROC}) > 0$) | Skip `C2`; document drift is not an item-level forgetting risk predictor |
| **`C3` (`ACR`)** | `s6.reliable_explainers.IG == True` **AND** `s6.drift_above_noise_gate.triggered == True` | `s6.silent_drift_detected.triggered == True` (`CC` attack drift $> \tau_{95}^{\text{cont}}$) **OR** **Test 7A-1 Positive** | Skip `C3`; document explanations do not silently erode prior to forgetting |
| **`C4a` (`DTUS` Scheduler)** | `s6.reliable_explainers.IG == True` **AND** `s6.drift_above_noise_gate.triggered == True` | **Test 7A-2 Positive:** Label-free drift predicts F1 drop $E_{p+1}^{\text{drop}}$ at $\ell \ge 1$ lead time | Skip `C4a` scheduler; report negative lead-time result |
| **`C4b` (`DTUS+` Budget Allocator)** | `s6.reliable_explainers.IG == True` **AND** `s6.drift_above_noise_gate.triggered == True` | **Always tested** whenever XAI is reliable and drift exceeds noise (directly tests the $5\% / 20\%$ SOC label-budget hypothesis even if `C4a` fails!) | Skip only if `XAI_RELIABLE == False` or `DRIFT_ABOVE_NOISE == False` |

---

## 3. Custom Algorithms `C1`–`C4`: Mathematical Formulations, Tensor Shapes & Modular Pseudocode

All four algorithms are specified below **before** the Stage 7 pipeline flow so their exact equations, hyperparameters, memory accounting, and tensor contracts are frozen prior to execution. Each algorithm plugs directly into Stage 5's `ReplayBufferManager` and `ContinualUpdateStep`.

---

### 3.1 Custom Algorithm `C1`: Topology-Aware Replay (`TAR`)

**Design Goal:** Preserve the critical $L^*$-hop topological context around stored **attack** exemplars under the exact same equalised $B$-flow memory cap as Stage 5 baselines—solving the two failure modes of naive `U5` subgraph replay: (a) wasting memory budget on redundant high-degree benign context edges, and (b) dropping high-importance multi-hop neighbours uniformly.

#### Mathematical Formulation
1. **Asymmetric Class Budget Allocation (Attack-Prioritised):**
   Reserve $15\%$ of total memory budget $B$ for Benign exemplars (as isolated flows or compact 1-hop samples, preserving benign plasticity without hoarding stale benign topology) and $85\%$ for Attack classes distributed evenly across active attack classes $\mathcal{Y}_{\text{atk}}^{(p)}$:
   $$B_{\text{ben}} = \lfloor 0.15 \, B \rfloor, \qquad B_c = \left\lfloor \frac{0.85 \, B}{|\mathcal{Y}_{\text{atk}}^{(p)}|} \right\rfloor \quad \forall c \in \mathcal{Y}_{\text{atk}}^{(p)}$$
2. **Diversity + Structural-Centrality Exemplar Scoring:**
   Within each attack class $c$, score candidate flows $e \in \mathcal{L}_{p, c}$ combining embedding diversity (distance to running class centroid $\boldsymbol{\mu}_c$, as in `ER-GNN`) and local attack-neighbourhood density $\rho_{\text{nbr}}(e)$ (number of incident edges sharing class $c$ within 1 hop):
   $$s_{\text{TAR}}(e) = \tilde{z}\!\left(\left\|\hat{\mathbf{u}}_e - \boldsymbol{\mu}_c\right\|_2^{-1}\right) + \eta_{\text{deg}} \, \tilde{z}\!\left(\ln(1 + \rho_{\text{nbr}}(e))\right), \quad \eta_{\text{deg}} = 0.5$$
   where $\tilde{z}(\cdot)$ denotes within-class z-score standardisation.
3. **Importance-Pruned Context Subgraph Extraction (No Random Pruning):**
   For each selected attack exemplar $e = (u_e, v_e)$, collect candidate $L^*$-hop incident edges $\mathcal{E}_{\text{cand}}(e)$ from period $p$'s graph. Score each context edge $e' \in \mathcal{E}_{\text{cand}}(e)$ by a fast **Temporal-Proximity & Gradient-Sensitivity Context Score**:
   $$\kappa(e' \mid e) = \exp\!\left(-\frac{|t_{e'}^{\text{start}} - t_e^{\text{start}}|}{\tau_{\text{ctx}}}\right) \cdot \left(1 + \left\|\frac{\partial z_{e, y_e}}{\partial \tilde{\mathbf{x}}_{e'}}\right\|_2\right), \quad \tau_{\text{ctx}} = 300\text{ s}$$
   Retain the top-$k_{\text{tar}}$ ($k_{\text{tar}} = 6$) highest-scoring context edges per exemplar, deduplicating shared edges across exemplars so overlapping attack neighbourhoods amortise memory! Enforce the strict hard invariant:
   $$\big|\mathcal{B}_{\text{ex}}\big| + \big|\mathcal{E}_{\text{ctx}} \setminus \mathcal{B}_{\text{ex}}\big| \le B$$
4. **Update Objective:** Combine class-balanced supervised loss + DER++ logit-distillation loss on replayed subgraphs, with a context-mask ensuring only labelled exemplars incur classification loss while context edges provide message-passing support:
   $$\mathcal{L}_{\text{TAR}} = \mathcal{L}_{\text{task}}(\mathcal{L}_p) + \alpha_{\text{tar}} \mathcal{L}_{\text{MSE}}\!\left(\mathbf{z}_{\mathcal{B}_{\text{ex}}, :C_{\text{old}}},\, \mathbf{z}_{\mathcal{B}_{\text{ex}}}^{\text{old}}\right) + \beta_{\text{tar}} \mathcal{L}_{\text{task}}(\mathcal{B}_{\text{ex}})$$

#### Tensor Shapes & Modular Pseudocode
* **Input:** `G_p` $(V_p, d_{N^*})$, `labelled_ids` $(M,)$, `model_p`, hard cap `budget_B`.
* **Stored State:** `exemplar_ids` $(B_{\text{ex}},)$ (`int64`), `context_ids` $(B_{\text{ctx}},)$ (`int64`), `old_logits` $(B_{\text{ex}}, C_{\max})$ (`float32`), guaranteed $B_{\text{ex}} + B_{\text{ctx}} \le B$.

```text
ALGORITHM C1_TAR_UpdateBuffer(buffer_state, G_p, labelled_ids, y_multi_p, model_p,
                              active_classes, budget_B, L_hops, k_tar=6):
    // 1. Asymmetric budget split: 15% Benign (isolated), 85% Attack (with pruned L-hop context)
    B_ben <- Floor(0.15 * budget_B)
    atk_classes <- [c FOR c IN active_classes IF c != 0]
    B_atk_total <- budget_B - B_ben
    B_per_atk   <- Floor(B_atk_total / Max(1, Len(atk_classes)))

    // Benign reservoir update (isolated flows, no stale topology hoarding)
    ben_exemplars <- UpdateReservoir(buffer_state.ben, FilterClass(labelled_ids, 0), cap=B_ben)

    // 2. Attack exemplar + importance-pruned subgraph selection per class
    atk_exemplars <- {}
    atk_context   <- Set()
    FOR c IN atk_classes:
        cand_c <- FilterClass(labelled_ids, c) U FilterClass(buffer_state.atk, c)
        scores <- ComputeTARScores(model_p, G_p, cand_c, c, eta_deg=0.5)   // Shape: (|cand_c|,)

        // Iteratively pick highest-scoring exemplars & top-k_tar high-kappa context edges
        // accounting for deduplicated shared edges within per-class cap B_per_atk
        used_c <- 0
        FOR e IN ArgsortDescending(scores):
            ctx_e <- TopKContextEdgesByKappa(model_p, G_p, e, L_hops, k=k_tar, tau_ctx_ms=300000)
            marginal_cost <- 1 + Len(ctx_e \ atk_context \ Set(atk_exemplars))
            IF used_c + marginal_cost <= B_per_atk:
                atk_exemplars[e] <- ExtractExemplarRecord(e, model_p, G_p)  // stores old_logits & old_C
                atk_context      <- atk_context U ctx_e
                used_c           <- used_c + marginal_cost
            ELSE:
                BREAK

    // Strict equalised memory assertion
    unique_ctx <- atk_context \ Set(atk_exemplars) \ Set(ben_exemplars)
    Assert Len(ben_exemplars) + Len(atk_exemplars) + Len(unique_ctx) <= budget_B
    RETURN TARState(ben_exemplars, atk_exemplars, unique_ctx)
```

---

### 3.2 Custom Algorithm `C2`: Explanation-Guided Replay (`XGR`)

**Design Goal:** Standard replay treats all exemplars within a class as equally vulnerable to forgetting. When Phase 7A confirms that per-item attribution drift predicts later forgetting, `XGR` prioritises retaining and replaying attack items with the **highest explanation instability** (while maintaining minimum class coverage so rare classes never starve).

#### Mathematical Formulation
1. **Per-Exemplar Attribution Memory:**
   Each stored exemplar $e \in \mathcal{B}$ caches its reference simplex attribution vector $\hat{\boldsymbol{\phi}}_e^{\text{ref}} \in \Delta^{d_{F^*} - 1}$ computed at its insertion period $q_e$ via Stage 6's fast differentiable attribution operator `compute_differentiable_anchor_attributions()`.
2. **Per-Item Instability Score (Updated After Each Period $p$):**
   For every active replay exemplar $e \in \mathcal{B}_{p-1}$, compute its current attribution $\hat{\boldsymbol{\phi}}_e^{(p)}$ under $(f_p, G_p)$ and its noise-normalised instability score:
   $$v_p(e) = \frac{1}{2} \left\|\hat{\boldsymbol{\phi}}_e^{(p)} - \hat{\boldsymbol{\phi}}_e^{\text{ref}}\right\|_1 \in [0, 1]$$
   Maintain an exponential moving average of instability $\bar{v}_p(e) = 0.7 \, v_p(e) + 0.3 \, \bar{v}_{p-1}(e)$ (initialised at class median $\bar{v}_{\text{med}, c}$ for newly arriving flows $e \in \mathcal{L}_p(b)$).
3. **Dual-Component Priority Retention & Sampling Distribution:**
   * **Buffer Retention (Per-Class Quota $q_c$):** Retain a hybrid mix of $70\%$ highest-instability exemplars ($\arg\max \bar{v}_p(e)$, protecting boundary/vulnerable attacks) and $30\%$ centroid-representative exemplars (preventing outlier overfitting).
   * **Mini-Batch Replay Sampling Probability (Temperature-Scaled):** Instead of uniform sampling from $\mathcal{B}_{p-1}$, sample replay items proportionally to instability with temperature $T_{\text{xgr}} = 0.2$ and uniform floor $\epsilon_{\text{uni}} = 0.1$:
     $$P_{\text{sample}}(e) = (1 - \epsilon_{\text{uni}}) \frac{\exp\!\left(\bar{v}_p(e) / T_{\text{xgr}}\right)}{\sum_{e' \in \mathcal{B}_{p-1}} \exp\!\left(\bar{v}_p(e') / T_{\text{xgr}}\right)} + \frac{\epsilon_{\text{uni}}}{|\mathcal{B}_{p-1}|}$$

#### Tensor Shapes & Modular Pseudocode
* **Additional Buffer Tensor:** `ref_phi` of shape $(B, d_{F^*})$ (`float16`, $< 0.5\text{ MB}$ for $B = 5\text{k}, d_{F^*} \le 50$) and `instability` of shape $(B,)$ (`float32`).

```text
ALGORITHM C2_XGR_ScoreAndSample(buffer_state, model_p, G_p, new_ids, y_multi_new,
                                active_classes, budget_B, T_xgr=0.2, eps_uni=0.1):
    // 1. Refresh instability scores on existing replay exemplars
    ex_ids   <- buffer_state.exemplar_ids                                 // Shape: (M_ex,)
    phi_curr <- compute_differentiable_anchor_attributions(model_p, G_p, ex_ids)  // (M_ex, d_F*)
    v_curr   <- 0.5 * Sum(Abs(phi_curr - buffer_state.ref_phi), axis=1)   // Shape: (M_ex,)
    buffer_state.v_ema <- 0.7 * v_curr + 0.3 * buffer_state.v_ema

    // 2. Compute reference attributions for new labelled candidates & merge per class
    phi_new <- compute_differentiable_anchor_attributions(model_p, G_p, new_ids)
    next_exemplars <- {}
    FOR c IN active_classes:
        q_c     <- ComputeBalancedClassQuota(budget_B, active_classes, c)
        k_inst  <- Floor(0.70 * q_c)
        k_cent  <- q_c - k_inst
        pool_c  <- MergeCandidates(buffer_state, new_ids, c, init_v=Median(buffer_state.v_ema[c]))

        // Pick top-k_inst most unstable + top-k_cent closest to class centroid
        sel_inst <- TopKByInstability(pool_c, k_inst)
        sel_cent <- TopKByCentroidProximity(pool_c \ sel_inst, k_cent, model_p, G_p)
        next_exemplars[c] <- sel_inst U sel_cent

    // 3. Build priority sampling vector P_sample of shape (|next_exemplars|,)
    probs <- (1.0 - eps_uni) * Softmax(next_exemplars.v_ema / T_xgr) + eps_uni / Len(next_exemplars)
    RETURN XGRState(next_exemplars, sampling_probs=probs)
```

---

### 3.3 Custom Algorithm `C3`: Asymmetric Attribution-Consistency Regulariser (`ACR`)

**Design Goal:** When Stage 6 detects silent reasoning erosion (`SILENT_DRIFT_DETECTED` on `CC` attack anchors) or Phase 7A confirms drift precedes forgetting, `ACR` directly penalises explanation drift during continual gradient updates. Crucially—matching our **asymmetric forgetting** insight—`ACR` regularises **Attack replay anchors only**, intentionally leaving **Benign** attributions unconstrained so the GNN maintains high benign plasticity under normal traffic drift!

#### Mathematical Formulation
Let $\mathcal{A}_{\text{reg}}^{(p)} \subseteq \mathcal{B}_{p-1}^{\text{atk}}$ be a mini-batch of $m_{\text{acr}} = 64$ stored **Attack** replay anchors (strictly $y_e \ne 0$), each with frozen reference attribution $\hat{\boldsymbol{\phi}}_e^{\text{ref}} \in \Delta^{d_{F^*} - 1}$ recorded when $e$ entered the buffer.

1. **Fast Differentiable Attribution Operator (Avoiding Second-Order OOM):**
   Backpropagating through a $64$-step Integrated Gradients loop at every SGD step is prohibitively expensive ($64\times$ memory). Instead, during training steps, `ACR` uses Stage 6's `compute_differentiable_anchor_attributions()` configured as a **smooth $m_{\text{tr}} = 4$-step Riemann IG approximation** (or 1-step smooth Input $\times$ Gradient with `create_graph=True`, ablated in Phase 7B) with respect to anchor $e$'s fixed origin class logit $z_{e, y_e}$:
   $$\boldsymbol{\phi}_e^{\text{diff}}(\boldsymbol{\theta}) = (\tilde{\mathbf{x}}_e - \mathbf{b}_{\text{benign}}) \odot \frac{1}{m_{\text{tr}}} \sum_{r=1}^{m_{\text{tr}}} \nabla_{\tilde{\mathbf{x}}_e} z_{e, y_e}\!\left(\mathbf{b}_{\text{benign}} + \frac{r}{m_{\text{tr}}}(\tilde{\mathbf{x}}_e - \mathbf{b}_{\text{benign}});\; \boldsymbol{\theta}, \mathcal{G}_p^{U}\right)$$
   Normalised via smooth L1 projection onto the simplex ($\epsilon = 10^{-6}$ for smooth gradients):
   $$\hat{\boldsymbol{\phi}}_e^{\text{diff}}(\boldsymbol{\theta}) = \frac{\sqrt{(\boldsymbol{\phi}_e^{\text{diff}})^2 + \epsilon}}{\sum_{j=1}^{d_{F^*}} \sqrt{(\phi_{e, j}^{\text{diff}})^2 + \epsilon}} \in \Delta^{d_{F^*} - 1}$$
2. **Asymmetric Attack-Only Consistency Penalty (Cosine + Smooth-L1 Hybrid):**
   $$\mathcal{L}_{\text{ACR}}(\boldsymbol{\theta}) = \frac{1}{|\mathcal{A}_{\text{reg}}^{(p)}|} \sum_{e \in \mathcal{A}_{\text{reg}}^{(p)}} \left[1 - \cos\!\left(\hat{\boldsymbol{\phi}}_e^{\text{diff}}(\boldsymbol{\theta}),\; \hat{\boldsymbol{\phi}}_e^{\text{ref}}\right) + \frac{1}{2} \left\|\hat{\boldsymbol{\phi}}_e^{\text{diff}}(\boldsymbol{\theta}) - \hat{\boldsymbol{\phi}}_e^{\text{ref}}\right\|_1\right]$$
   *(Explicit Benign Plasticity Exemption: $\mathbb{I}(y_e = 0) \implies$ weight $= 0$. Also ablated in Phase 7B against a Symmetric Attack+Benign variant `ACR-Sym` to empirically verify that exempting Benign anchors improves Benign FPR!)*
3. **Optional NetFlow v3 Temporal-Drift Guard (Activated if Stage 6 flags excessive temporal shift $|\Delta_{\text{signed}} \psi_{\text{temp}}| > 0.10$):**
   Add an explicit temporal-group share stability term:
   $$\mathcal{L}_{\text{temp}}(\boldsymbol{\theta}) = \frac{1}{|\mathcal{A}_{\text{reg}}^{(p)}|} \sum_{e \in \mathcal{A}_{\text{reg}}^{(p)}} \left(\mathbf{m}_{\text{temp}}^{*\top} \hat{\boldsymbol{\phi}}_e^{\text{diff}}(\boldsymbol{\theta}) - \mathbf{m}_{\text{temp}}^{*\top} \hat{\boldsymbol{\phi}}_e^{\text{ref}}\right)^2$$
4. **Total Continual Update Loss:**
   $$\mathcal{L}_{\text{total}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{CL}}(\boldsymbol{\theta}) + \lambda_{\text{acr}} \, \mathcal{L}_{\text{ACR}}(\boldsymbol{\theta}) + \lambda_{\text{temp}} \, \mathcal{L}_{\text{temp}}(\boldsymbol{\theta})$$
   with $\lambda_{\text{acr}} \in \{0.1, 0.5, 1.0\}$ screened once on Period $1 \to 2$ Validation in `S2` (and $\lambda_{\text{temp}} \in \{0.0, 0.5\}$).

#### Tensor Shapes & Modular Pseudocode
* **Input:** `anchor_batch_atk` $(m_{\text{acr}},)$ (`int64`, $m_{\text{acr}} = 64$), `ref_phi` $(m_{\text{acr}}, d_{F^*})$ (`float32`).
* **Output:** Scalar differentiable tensor `loss_acr` `()` (`float32`), plugged directly into Stage 5's `ContinualUpdateStep(..., extra_loss_fn=C3_ACR_Loss)`.

```text
ALGORITHM C3_ACR_ExtraLoss(model, G_p, replay_buf, b_benign, m_temp_F,
                           lambda_acr, lambda_temp=0.0, m_acr=64, m_tr=4):
    // Sample strictly ATTACK exemplars (y_multi != 0) -> leaves Benign plastic!
    atk_batch, ref_phi <- replay_buf.sample_attack_anchors_with_ref_phi(k=m_acr)
    IF Len(atk_batch) == 0:
        RETURN Tensor(0.0)

    // Differentiable attribution pass (create_graph=True for second-order weight updates)
    phi_diff <- compute_differentiable_anchor_attributions(
        model, G_p, atk_batch, baseline=b_benign, steps=m_tr, create_graph=True
    )                                                             // Shape: (m_acr, d_F*)

    // Smooth simplex normalisation
    mag      <- Sqrt(phi_diff^2 + 1e-6)
    phi_hat  <- mag / Sum(mag, dim=1, keepdim=True)               // Shape: (m_acr, d_F*)

    // Cosine + L1 attribution consistency loss
    cos_loss <- Mean(1.0 - CosineSimilarity(phi_hat, ref_phi, dim=1))
    l1_loss  <- Mean(0.5 * Sum(Abs(phi_hat - ref_phi), dim=1))
    loss     <- lambda_acr * (cos_loss + l1_loss)

    // Optional NetFlow v3 temporal-share stability guard
    IF lambda_temp > 0.0:
        psi_curr <- MatMul(phi_hat, m_temp_F)                     // Shape: (m_acr,)
        psi_ref  <- MatMul(ref_phi, m_temp_F)                     // Shape: (m_acr,)
        loss     <- loss + lambda_temp * Mean((psi_curr - psi_ref)^2)

    RETURN loss
```

---

### 3.4 Custom Algorithm `C4`: Drift-Triggered Update & Budget Scheduler (`DTUS+`)

`DTUS+` operationalises label-free explanation drift in two decoupled, independently testable SOC modules (both requiring **zero ground-truth labels** prior to analyst query):

#### Sub-Module `C4a`: Noise-Calibrated Drift-Triggered Update Scheduler
Instead of updating blindly at every period (which wastes compute and can hurt accuracy under label delay or noisy bursts), `C4a` triggers a model update at period $p$ **only when** label-free explanation drift on incoming traffic $\mathcal{U}_p$ exceeds a noise-calibrated threshold anchored directly to Stage 4's Continuation-Null ceiling $\tau_{95}^{\text{cont}}$:

$$\text{TriggerUpdate}(p) = \mathbb{I}\!\left(D_{\text{lf}}^{\text{global}}(p) > \gamma_{\text{trig}} \cdot \tau_{95}^{\text{cont, glob}} \;\;\lor\;\; \text{ER}_{\text{cont}}^{\text{lf}}(p) > \theta_{\text{er}}\right)$$

with pre-registered calibration parameters $\gamma_{\text{trig}} \in \{1.0, 1.5\}$ and exceedance-rate threshold $\theta_{\text{er}} = 0.25$ (screened once on Period $1 \to 2$ Val; plus a safety heartbeat: if $p_{\text{since\_last}} \ge 3$ periods under $K = 10$, log skipped-update savings).
* **Baselines Compared Against `C4a`:** (1) Always-Update (Stage 5 standard), (2) Never-Update (`Frozen`), (3) Entropy-Triggered Scheduler ($\bar{H}(\mathcal{U}_p) > \tau_{\text{ent}}$ calibrated to match `C4a`'s exact total update count), and (4) Fixed Periodic Update (same total update count).

#### Sub-Module `C4b`: Explanation-Drift Active Label-Budget Allocator ($b \in \{5\%, 20\%\}$)
Under a strict SOC analyst capacity of $b \in \{5\%, 20\%\}$ ($q_p(b) = \lfloor b \cdot |\mathcal{I}_p^{\text{train}}(S)| \rfloor$ flows per period), `C4b` scores every unlabelled candidate flow $i \in \mathcal{I}_p^{\text{train}}(S)$ using **Label-Free Per-Flow Attribution Drift** via Stage 6's `compute_label_free_flow_drift()` (comparing current deployed model $f_{p-1}$ on incoming streaming graph $G_p^{\text{eval}}$ against the Period-1 reference model $f_1$ or isolated self-edge context, with respect to the smooth binary attack log-odds margin $g_{\text{lf}}$):

$$d_{\text{lf}}(i) = \frac{1}{2} \left\|\hat{\boldsymbol{\phi}}_i^{\text{lf}}\!\left(f_{p-1}, G_p^{\text{eval}}\right) - \hat{\boldsymbol{\phi}}_i^{\text{lf}}\!\left(f_{\text{ref}}, G_p^{\text{ref}}\right)\right\|_1 \in [0, 1]$$

To prevent selecting near-duplicate flood flows from a single noisy host, `C4b` supports two cleanly tested acquisition rules passed into Stage 4's `select_budgeted_indices()`:
1. **Pure Drift (`DTUS-Drift`):** $a_{\text{drift}}(i) = d_{\text{lf}}(i)$.
2. **Hybrid Drift-Entropy (`DTUS-Hybrid` — Ablation):** Combines normalised explanation drift with normalised prediction entropy to query flows that are *both* uncertain and structurally/reasoning-shifted:
   $$a_{\text{hyb}}(i) = \frac{1}{2} \, \operatorname{RankNorm}\!\big(d_{\text{lf}}(i)\big) + \frac{1}{2} \, \operatorname{RankNorm}\!\big(H(i)\big) \in [0, 1]$$
   where $\operatorname{RankNorm}(v_i) = \frac{\operatorname{rank}(v_i)}{M} \in (0, 1]$ ensures scale invariance without tuning weights.
* **Baselines Compared Against `C4b` (Exact Same Budget $q_p(b)$):** Stage 4/5's `Random`, `Prediction-Entropy` (Uncertainty Sampling), and `Stratified-Oracle` (upper bound).

#### Tensor Shapes & Modular Pseudocode
* **Input:** `candidate_flow_ids` $(M,)$ (`int64`), `G_eval` streaming graph, `budget_q` (`int`).
* **Output:** `should_update` (`bool`) for `C4a`; `selected_flow_ids` `(budget_q,)` (`int64`) for `C4b`.

```text
ALGORITHM C4_DTUS_Plus_ScheduleAndSelect(model_prev, model_ref, G_eval, G_ref,
                                         U_p_ids, candidate_train_ids, budget_q,
                                         noise_floors, xai_cfg, mode, seed):
    // --- Sub-Module C4a: Label-Free Update Gate on Monitoring Pool U_p ---
    Phi_lf_curr <- compute_label_free_flow_drift(model_prev, None, G_eval, U_p_ids, xai_cfg, return_raw=True)
    D_lf_glob   <- 0.5 * Sum(Abs(Mean(Phi_lf_curr, axis=0) - prev_lf_profile))
    er_lf       <- Mean(PerFlowDrift(Phi_lf_curr, prev_lf_profile) > noise_floors.cont_q95)
    should_upd  <- (D_lf_glob > gamma_trig * noise_floors.cont_glob_q95) OR (er_lf > 0.25)

    IF NOT should_upd AND mode == "C4a_schedule_only":
        RETURN False, Empty()

    // --- Sub-Module C4b: Active Label-Budget Allocation on candidate_train_ids ---
    // To keep 5%/20% selection fast on large periods, compute 8-step label-free IG in mini-batches
    d_lf <- compute_label_free_flow_drift(model_prev, model_ref, G_eval, G_ref,
                                          candidate_train_ids, xai_cfg)    // Shape: (M,)

    IF mode == "DTUS-Drift":
        acq_scores <- d_lf
    ELSE IF mode == "DTUS-Hybrid":
        H_scores   <- ComputePredictionEntropy(model_prev, G_eval, candidate_train_ids)  // Shape: (M,)
        acq_scores <- 0.5 * RankNormalise(d_lf) + 0.5 * RankNormalise(H_scores)

    selected_ids <- select_budgeted_indices(candidate_train_ids, acq_scores,
                                            budget_q=budget_q, tie_break_seed=seed)
    RETURN True, selected_ids
```

---

### 3.5 Principled Multi-Algorithm Composition (`C-Combo`)
If two or more custom algorithms trigger (e.g., `C1` + `C3` + `C4b`), Stage 7 evaluates **each triggered algorithm individually** first (clean attribution of gains), and then tests **one single composed system `C-Combo`** combining the orthogonal triggered mechanisms (buffer/topology from `C1`/`C2`, regulariser from `C3`, and scheduler/allocator from `C4`)—avoiding an unmanageable $2^4$ combinatorial grid.

---

## 4. Phase 7B: Controlled Evaluation & Ablation Protocol

Every triggered custom algorithm is evaluated across **5 independent seeds** (`[42, 43, 44, 45, 46]`) on identical Stage 4 streams (`S1`, `S2`, `S3`) and Stage 5 frozen backbone (`E-GraphSAGE`, plus top alternative backbone `E-GAT`/`GINE` for the winning custom method):

| Triggered Method | Exact Head-to-Head Baselines (from Stage 5) | Primary Evaluation Regimes | Mandatory Ablations |
| :--- | :--- | :--- | :--- |
| **`C1` (`TAR`)** | `Replay-Balanced` (`U3`/`U5`), `DER++` (`U3`/`U5`), `ER-GNN` (`U5`) under **exact same $B \in \{1\text{k}, 5\text{k}, 20\text{k}\}$** | `S1`, `S2`, `S3` ($K=5, 10$), $b=100\%$ | (1) `TAR` with uniform context pruning vs. $\kappa$-pruning; (2) Asymmetric $85/15$ vs. symmetric class split |
| **`C2` (`XGR`)** | `Replay-Balanced`, `Herding`, `ER-GNN` (same policy $U^*$ and budget $B = 5\text{k}$) | `S1`, `S2`, `S3` ($K=5, 10$), $b=100\%$ | `XGR` ($70\%$ unstable + $30\%$ centroid) vs. $100\%$ unstable (verifies outlier-overfitting safeguard) |
| **`C3` (`ACR`)** | Base CL method (`DER++` / `ER-GNN` without `ACR`), `TWP`, `Joint-Offline` | `S1`, `S2`, `S3` ($K=5, 10$), $b=100\%$ | (1) **`ACR` Attack-Only vs. `ACR-Sym` (Attack+Benign)** (tests Benign Plasticity hypothesis!); (2) $\lambda_{\text{temp}} > 0$ vs. $0$ |
| **`C4a` (`DTUS`)** | Always-Update, `Frozen`, **Entropy-Triggered (matched update count)**, Periodic (matched count) | `S1`, `S2`, `S3` ($K=10$, $d \in \{0, 1\}$) | Compare total wall-clock update seconds & analyst labels saved vs. $\overline{\text{MacroF1}}^{\text{online}}$ & $\overline{\text{FPR}}_{\text{ben}}$ |
| **`C4b` (`DTUS+`)** | `Random`, **`Prediction-Entropy` (Stage 5)**, `Stratified-Oracle` (upper bound) | `S1`, `S2` ($K=5, 10$), **$b \in \{5\%, 20\%\}$** | `DTUS-Drift` vs. `DTUS-Hybrid` (Drift + Entropy); track rare-attack discovery rate inside the $5\%$ queried pool |

**Statistical Sign-Off Criterion for Claiming Improvement:** A custom algorithm is claimed to beat its strongest Stage 5 baseline **only if** it achieves:
1. $95\%$ paired bootstrap $\text{CI}_{\text{lo}} > 0$ on at least one primary metric ($\text{ASPS}$, $\overline{\text{MacroF1}}^{\text{online}}$, $\text{BWT}_{\text{attack}}$, or $\text{FPR}_{\text{ben}}$ reduction, or compute/label savings at non-inferior accuracy within $-0.005$ Macro-F1);
2. Holm-corrected Wilcoxon signed-rank $p < 0.05$; AND
3. Non-catastrophic explanation drift (verified by running Stage 6's `IG` $2 \times 2$ audit on the winning custom algorithm's Tier-1 checkpoints!).

---

## 5. Phase 7C: Held-Out Generalisation & Replication on `NF-ToN-IoT-v3`

Per Study Plan Sections 6 and 16, `NF-ToN-IoT-v3` (`ton_iot_v3`, 10 attack categories, IoT telemetry traffic) is strictly quarantined until the entire Stages 1–7 protocol is frozen on the two primary datasets (`unsw_v3`, `cic2018_v3`).

### 5.1 Strict Frozen-Protocol Replication Rules
1. **Zero Protocol Re-Engineering:** Execute Stages 1 $\to$ 7 sequentially on `ton_iot_v3` using the exact frozen code, exact thresholds ($\tau_{\text{corr}} = 0.95$, $n_{\min} = 20$, $L^*$-selection rule, noise-floor quantiles $\tau_{95}^{\text{cont}}$, trigger formulas, and custom algorithm hyperparameters—only model weights, Period-1 scalers, and `G*`/`F*`/`N*` suitability selections are computed freshly from `ton_iot_v3` Period 1!).
2. **Cross-Dataset Transfer Audit:** Record a structured **3-Dataset Generalisation Matrix** across (`unsw_v3`, `cic2018_v3`, `ton_iot_v3`) comparing:
   * RQ1 Verdict (`SUITABLE_CONFIRMED` / `AGGREGATION_ONLY` / `NEGATIVE_SUITABILITY`) and winning graph $G^*$.
   * RQ2 Primary task, chain prevalence gate, and hop-depth $L^*$.
   * RQ3 Winning CL family, optimal graph-update policy (`U1`–`U5`), and Attack-Stability vs. Benign-Plasticity trade-off.
   * RQ4 $2 \times 2$ `DOMINANT_DRIFT_SOURCE` ($\bar{\omega}_{\text{policy}}$ vs. $\bar{\omega}_{\text{weight}}$) and signed NetFlow v3 temporal shift $\Delta_{\text{signed}} \psi_{\text{temp}}$.
   * RQ5 Triggered `C1`–`C4` gains (reporting explicitly whether any algorithm that won on enterprise traffic `UNSW`/`CIC2018` transfers to IoT traffic `ToN-IoT`).

---

## 6. Phase 7D: Automated Overall Paper-Case Synthesis

Stage 7 programmatically maps the verified results across the primary datasets and replication dataset into the three pre-registered publication narratives from Study Plan Section 14:

```text
IF (RQ1.verdict == "SUITABLE_CONFIRMED" on >= 1 primary dataset)
   AND (RQ3.best_CL beats Naive-FT & Frozen with CI_lo > 0)
   AND (RQ4.DRIFT_ABOVE_NOISE == True)
   AND (Any of C1..C4 beats strongest Stage 5 baseline with CI_lo > 0):
       PAPER_CASE <- "BEST"
       // Claim: Full validated recipe — topology-verified graph design, asymmetric update policy,
       //        2x2 drift diagnostics, and empirically validated custom drift/topology algorithm(s).

ELSE IF (RQ1.verdict IN {"SUITABLE_CONFIRMED", "AGGREGATION_ONLY"})
        AND (RQ3.best_CL beats Naive-FT with CI_lo > 0):
       PAPER_CASE <- "MIXED"
       // Claim: Validated asymmetric continual update-policy guidance + noise-calibrated 2x2 GNN
       //        explanation-drift protocol & NetFlow v3 temporal audit (with clean negative result on RQ5 triggers).

ELSE:
       PAPER_CASE <- "CAUTIONARY"
       // Claim: Rigorous empirical evidence on when GNN message passing adds little beyond
       //        engineered rolling host aggregates (T4) on NetFlow v3, plus continual & 2x2 drift
       //        diagnostics on the best available graph construction.
```

---

## 7. End-to-End Pseudocode (Stage 7)

```text
ALGORITHM Stage7_SignalUtilityCustomAlgsAndReplication(primary_datasets=["unsw_v3", "cic2018_v3"],
                                                       replication_dataset="ton_iot_v3",
                                                       seeds=[42, 43, 44, 45, 46]):

    all_dataset_reports <- {}

    FOR dataset_id IN primary_datasets:
        // ---------------------------------------------------------
        // 7.0 Load Immutable Stage 1-6 Artifacts & Manifests
        // ---------------------------------------------------------
        s1..s4_ctx    <- LoadStages1To4Context(dataset_id)
        s5_manifest   <- LoadStage5Manifest(dataset_id)
        s5_online     <- LoadParquet(dataset_id, "stage5/online_trajectories.parquet")
        s5_retro      <- LoadNPZ(dataset_id,     "stage5/retro_forgetting_matrices.npz")
        s6_manifest   <- LoadStage6Manifest(dataset_id)
        s6_anchor_df  <- LoadParquet(dataset_id, "stage6/anchor_drift_trajectories.parquet")
        s6_unlab_df   <- LoadParquet(dataset_id, "stage6/unlabelled_monitoring_drift.parquet")

        // ---------------------------------------------------------
        // 7.1 Phase 7A: RQ5 Signal Utility Tests & Trigger Evaluation
        // ---------------------------------------------------------
        test_7A1 <- EvaluatePerAnchorDriftToForgetting(
            s6_anchor_df, s5_retro, control_for=["entropy", "margin"], bootstrap_B=1000
        )
        test_7A2 <- EvaluateLabelFreeLeadLagF1Drop(
            s6_unlab_df, s5_online, drop_thresholds=[0.03, 0.05, 0.08], lags=[0, 1, 2],
            control_signal="mean_entropy"
        )
        triggers <- EvaluateMasterTriggerMatrix(s5_manifest, s6_manifest, test_7A1, test_7A2)
        // triggers = {C1: bool, C2: bool, C3: bool, C4a: bool, C4b: bool}

        // ---------------------------------------------------------
        // 7.2 Phase 7B: Build, Screen & Benchmark Triggered C1-C4
        // ---------------------------------------------------------
        best_base_cl     <- s5_manifest.best_methods_by_family["flow_replay"]
        best_policy      <- s5_manifest.best_policy_overall
        custom_results   <- {}

        IF triggers["C1"]:
            // Equalised B in {1k, 5k, 20k} across S1, S2, S3 (K=5, 10) + ablations
            custom_results["C1"] <- RunControlledBenchmark(
                dataset_id, method="C1_TAR", hook=C1_TAR_UpdateBuffer,
                budgets_B=[1000, 5000, 20000], scenarios=["S1", "S2", "S3"],
                K_list=[5, 10], ablations=["uniform_ctx", "symmetric_split"], seeds=seeds
            )

        IF triggers["C2"]:
            custom_results["C2"] <- RunControlledBenchmark(
                dataset_id, method="C2_XGR", hook=C2_XGR_ScoreAndSample,
                base_policy=best_policy, budget_B=5000, scenarios=["S1", "S2", "S3"],
                K_list=[5, 10], ablations=["100pct_unstable"], seeds=seeds
            )

        IF triggers["C3"]:
            // Screen lambda_acr once on Period 1->2 Val in S2, then freeze
            lam_acr, lam_temp <- ScreenC3LambdaOnPeriod1To2Val(dataset_id, best_base_cl, best_policy)
            custom_results["C3"] <- RunControlledBenchmark(
                dataset_id, method="C3_ACR", base_cl=best_base_cl, base_policy=best_policy,
                extra_loss_fn=Bind(C3_ACR_ExtraLoss, lam_acr, lam_temp),
                scenarios=["S1", "S2", "S3"], K_list=[5, 10],
                ablations=["ACR_Sym_AttackPlusBenign", "no_temp_guard"], seeds=seeds
            )

        IF triggers["C4a"]:
            gamma_trig <- ScreenC4aThresholdOnPeriod1To2Val(dataset_id)
            custom_results["C4a"] <- RunSchedulerBenchmark(
                dataset_id, scheduler=Bind(C4_DTUS_Plus_ScheduleAndSelect, mode="C4a_schedule_only", gamma=gamma_trig),
                matched_controls=["Entropy_MatchedCount", "Periodic_MatchedCount", "Always_Update", "Frozen"],
                scenarios=["S1", "S2", "S3"], K=10, delays=[0, 1], seeds=seeds
            )

        IF triggers["C4b"]:
            // Active SOC Label-Budget Showdown at b in {5%, 20%} vs Random, Entropy & Oracle
            custom_results["C4b"] <- RunLabelBudgetBenchmark(
                dataset_id, allocators=["DTUS-Drift", "DTUS-Hybrid"],
                baselines=["Random", "Prediction-Entropy", "Stratified-Oracle"],
                base_cl=best_base_cl, base_policy=best_policy,
                label_budgets=[0.05, 0.20], scenarios=["S1", "S2"], K_list=[5, 10], seeds=seeds
            )

        // Compose orthogonal triggered methods into one C-Combo if >= 2 triggered
        triggered_list <- [k FOR k, v IN triggers.items() IF v == True]
        IF Len(triggered_list) >= 2:
            custom_results["C_Combo"] <- RunComposedCustomBenchmark(
                dataset_id, triggered_list, best_base_cl, best_policy, seeds=seeds
            )

        // Post-hoc XAI Verification: run Stage 6 IG 2x2 audit on top winning custom run
        IF Len(custom_results) > 0:
            xai_verify <- VerifyCustomAlgorithmDriftReduction(dataset_id, custom_results, s6_manifest)

        // Pairwise Bootstrap CI + Wilcoxon + Holm correction vs Stage 5 baselines
        s7_stats <- ComputeStage7StatsAgainstStage5(dataset_id, custom_results, s5_manifest)
        SaveStage7DatasetArtifacts(dataset_id, test_7A1, test_7A2, triggers,
                                   custom_results, xai_verify, s7_stats)
        all_dataset_reports[dataset_id] <- {triggers, test_7A1, test_7A2, s7_stats}

    // ---------------------------------------------------------
    // 7.3 Phase 7C: Frozen-Protocol Replication on NF-ToN-IoT-v3
    // ---------------------------------------------------------
    // Runs Stages 1 -> 7 strictly in frozen-protocol mode (zero threshold edits)
    RunFrozenPipelineStage1To6(replication_dataset)
    rep_report <- RunStage7FrozenReplication(replication_dataset,
                                             primary_triggers=all_dataset_reports,
                                             seeds=seeds)
    all_dataset_reports[replication_dataset] <- rep_report

    // ---------------------------------------------------------
    // 7.4 Phase 7D: Paper-Case Synthesis, Publication Tables & Final Exit Gate
    // ---------------------------------------------------------
    paper_case   <- SynthesiseOverallPaperCase(all_dataset_reports)
    pub_bundle   <- CompileLatexTablesAndFigureData(all_dataset_reports, paper_case)
    SaveFinalProjectSummary(all_dataset_reports, paper_case, pub_bundle)
    RunStage7FinalExitGateAssertions(primary_datasets + [replication_dataset])
    RETURN paper_case, pub_bundle
```

---

## 8. Output Artifact Contract (Final Reusable Research & Publication Bundle)

Stage 7 writes per-dataset artifacts under `artifacts/stage7/{dataset_id}/` and a cross-dataset publication archive under `artifacts/final_publication_bundle/`:

```text
artifacts/stage7/{dataset_id}/
├── stage7_manifest.json              # Master trigger verdicts, winning custom algs, statistical sign-off
├── rq5_signal_utility.json           # Test 7A-1 (partial corr, LR p-val, dAUROC) & Test 7A-2 (lead-lag AUPRC)
├── custom_algs_summary.parquet       # Full Attack Stability, Benign Plasticity, cost & label-savings metrics
├── custom_algs_ablations.parquet     # C1-C4 ablation tables (ACR Attack-Only vs Sym, DTUS-Drift vs Hybrid, etc.)
├── custom_algs_xai_audit.parquet     # Stage 6 IG 2x2 verification confirming drift/temporal-shift behaviour
├── statistical_comparisons_s7.json   # Paired bootstrap CIs, Holm-adjusted Wilcoxon p-values, Cliff's delta
└── test_eval_log.jsonl               # Append-only audit log of all Stage 7 test evaluations

artifacts/final_publication_bundle/
├── paper_case_synthesis.json         # Final BEST / MIXED / CAUTIONARY verdict + cross-dataset transfer matrix
├── replication_ton_iot_report.json   # Frozen-protocol replication summary on NF-ToN-IoT-v3
├── tables_latex/                     # Auto-generated publication-ready .tex tables (RQ1-RQ5 + ablations)
├── figure_data/                      # Clean tidy CSVs for plotting (2x2 bars, Pareto curves, lead-lag, 5% budget)
└── full_provenance_checksums.json    # SHA-256 hashes of Stages 1-7 manifests + git commit SHA
```

### 8.1 Canonical `stage7_manifest.json` Schema
```json
{
  "dataset_id": "unsw_v3",
  "rq5_signal_verdicts": {
    "per_anchor_drift_predicts_forgetting": true,
    "lr_test_p_value_holm": 0.0004,
    "delta_auroc_over_entropy": 0.062,
    "label_free_drift_leads_f1_drop": true,
    "lead1_auroc_drift": 0.74,
    "lead1_auroc_entropy": 0.61
  },
  "trigger_matrix": {
    "C1_TAR": true,
    "C2_XGR": true,
    "C3_ACR": true,
    "C4a_DTUS_Scheduler": true,
    "C4b_DTUS_Allocator": true
  },
  "validated_winners_over_stage5": {
    "C1_TAR_beats_stage5_replay": true,
    "C2_XGR_beats_stage5_replay": false,
    "C3_ACR_beats_base_and_sym": true,
    "C4a_saves_cost_non_inferior": true,
    "C4b_beats_entropy_at_5pct": true
  },
  "xai_drift_verified_on_custom": true
}
```

---

## 9. Automated Final Exit Gate (End-to-End Pipeline Sign-Off)

Stage 7—and the entire 7-stage experimental study—is marked **COMPLETE** only when all 10 automated assertions pass across both primary datasets and the `NF-ToN-IoT-v3` replication:

1. **Trigger Fidelity Audit:** Assert that **zero** custom algorithms with `trigger == False` were tuned or selectively cherry-picked, and that every algorithm with `trigger == True` completed all 5 seeds and all mandatory ablations.
2. **Equalised Memory Budget Invariant (`C1`, `C2`):** Assert `total_unique_flows <= budget_B` across every period of `C1` (`TAR`) and `C2` (`XGR`)—including all deduplicated context edges—matching Stage 5's replay cap to the exact flow.
3. **Asymmetric Exemption Verification (`C3`):** Unit-test `C3_ACR_ExtraLoss` with a batch containing mixed Benign (`y == 0`) and Attack (`y > 0`) flows; assert gradients of `loss_acr` with respect to Benign-only anchor features are identically zero, and verify `ACR-Sym` ablation was executed for direct comparison.
4. **Zero Label-Leakage Audit (`C4a`, `C4b`):** Unit-test `C4_DTUS_Plus_ScheduleAndSelect` by scrambling all ground-truth Period-$p$ labels prior to selection and asserting `should_upd` and `selected_ids` are bit-for-bit unchanged.
5. **Exact Budget & Matched-Count Parity (`C4`):** Assert `Len(selected_ids) == q_p(b)` at every $5\% / 20\%$ period for `C4b`, and assert `Entropy_MatchedCount` and `Periodic_MatchedCount` baselines performed the exact same total number of updates as `C4a`.
6. **Confounder Control Integrity (Phase 7A):** Assert Test 7A-1 evaluated incremental validity over both `entropy` and `margin` strictly on `CC`/`CW` currently-correct anchors, and Test 7A-2 evaluated lag $\ell = 1$ strictly using pre-update unlabelled monitoring drift $s_p^{\text{drift}}$ against future drop $\Delta \text{F1}_{p+1}$.
7. **Post-Hoc XAI Verification on Custom Winners:** Assert `custom_algs_xai_audit.parquet` exists for every validated winning custom algorithm, verifying zero `NaN`/`Inf` attributions and quantifying its impact on Stage 6's $2 \times 2$ drift and NetFlow v3 temporal share.
8. **Replication Protocol Purity (`NF-ToN-IoT-v3`):** Assert `ton_iot_v3` ran with the exact same `git_commit` SHA and frozen protocol constants as `unsw_v3` and `cic2018_v3`, with zero dataset-specific threshold edits.
9. **Statistical Completeness:** Assert every primary claim in `tables_latex/` reports `mean ± std` over 5 seeds, $95\%$ paired bootstrap CIs, Holm-adjusted Wilcoxon $p$-values, and Cliff's $\delta$ effect sizes.
10. **Full Provenance Sign-Off:** Assert `full_provenance_checksums.json` records valid SHA-256 hashes linking `stage1` $\to$ `stage2` $\to$ `stage3` $\to$ `stage4` $\to$ `stage5` $\to$ `stage6` $\to$ `stage7` manifests with zero missing or orphaned artifacts.
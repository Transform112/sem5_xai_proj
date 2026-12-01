# Updating Graph-Based Intrusion Detectors Under Drift: Graph Suitability, Continual Update Policies, and Explanation Drift on NetFlow v3

**Document type:** Study plan (v2.0) | **Extends:** CLEX (Cossu, Spinnato, Guidotti, Bacciu) | **Scope:** GNN only, NetFlow v3 only

---

## 1. The Topic in Plain Terms

A network intrusion detector is deployed once, but traffic and attacks keep changing. The detector must be updated on new data without forgetting old attacks—while still adapting to evolving benign traffic so false alarms do not spike. Graph neural networks (GNNs) add a second problem: the detector reads a *graph* of who talks to whom, so an update changes both the **model weights** and the **graph structure** it sees.

CLEX showed that when a model is trained continually, the *reasons* behind its predictions (its explanations) can drift even when accuracy looks fine. That work used static images and sequences, not dynamic graphs and not network security.

This study asks, on realistic chronological NetFlow v3 data:
1. Do graphs actually help on these datasets, and which graph design works once topology and identity shortcuts are controlled?
2. Which actionable GNN task formulation is reliable operationally (flow, host, subgraph/attack chain)?
3. Which update strategies and graph-update policies balance **attack stability** (no forgetting of attacks) with **benign plasticity** (adapting to normal traffic drift) under realistic budgets?
4. How much do explanations drift across updates beyond normal noise, is that drift driven by **model weights** or **graph-update policies**, and does attribution shift onto NetFlow v3 temporal features?
5. Can explanation drift be used to guide *when* to update and *which* flows to label under a strict SOC labeling budget?

---

## 2. Aim and Goal

**Aim:** Produce evidence-based guidance for training and updating GNN intrusion detectors under realistic deployment conditions.

**Goal (deliverables):**
- A validated recipe for graph construction and NetFlow v3 feature usage (including temporal-feature ablation).
- A task recommendation (edge, node, subgraph/chain) with an exploratory multi-hop attack-chain evaluation.
- A ranked comparison of continual-learning methods and graph-update policies under memory, compute, label-delay, and label-budget constraints, explicitly separating attack stability from benign plasticity.
- A reliable measurement protocol for GNN explanation drift with noise floors, a **2×2 weight-vs-policy drift decomposition**, and NetFlow v3 temporal attribution tracking.
- Up to four custom update/selection algorithms, built only where experimental triggers justify them (Section 10.3).

---

## 3. Relation to Previous Work & Literature-Backed Scope Decisions

### 3.1 Prior Work and Gaps

| Work | What it does | Gap this study addresses / Role here |
|---|---|---|
| E-GraphSAGE (Lo et al., NOMS 2022) | Edge-classification GNN for flow-based NIDS | Static train/test; no continual update; no explanations |
| NetFlow datasets (Sarhan et al., 2020, 2022) | Standardised NetFlow feature sets (v1, v2) | Datasets only; establishes standardised feature set |
| NetFlow v3 (Luay et al., 2025) | Adds temporal features (53 features total) | No graph, continual, or temporal-attribution drift study |
| CLEX (Cossu et al., 2023, 2024) | Explanation Drift protocol in continual learning | Images and sequences; no dynamic graph-update policies; not security |
| GNN explainability survey (Yuan et al., 2022) | Taxonomy of GNN explainers | Static models; no drift over updates |
| GNN-for-NIDS survey (Bilot et al., 2023) | Reviews GNN NIDS and operational tasks | Reports detection; few realistic temporal protocols |
| Graph continual learning (ER-GNN, TWP; verify citations) | Forgetting control on graph benchmarks | Not NIDS; not explanation-aware; no asymmetric benign/attack analysis |
| Arp et al. (USENIX Security 2022) | ML-in-security pitfalls (leakage, IP shortcuts) | Protocol checklist and justification for default IP anonymisation |
| van de Ven & Tolias (2019); Masana et al. (2022) | Continual learning taxonomy & class-incremental benchmarks | Justifies trimming pure regularisation sweeps in class-incremental NIDS |
| Sundararajan et al. (2017); Adebayo et al. (2018) | Axiomatic attribution (IG) & explainer sanity checks | Justifies IG over Gradient $\times$ Input and anchors sanity checks |

### 3.2 Deliberate Exclusions Justified by Prior Literature

To focus compute on open research questions rather than re-proving established findings, the following elements are excluded by citation rather than tested exhaustively:

| Excluded Element | Citation / Basis | Rationale & Retained Alternative |
|---|---|---|
| **Whole-window (graph-level) classification** (Stage B) | Bilot et al. (2023) | Coarse window-level alarms are non-actionable for SOC analysts because they do not isolate the malicious host or flow. **Retained:** Edge (flow), Node (host), and Subgraph/Chain tasks. |
| **Exhaustive feature-selection sweep** (MI, XGBoost permutation, L1 stability) (Stage A) | Sarhan et al. (2020, 2022); Luay et al. (2025) | NetFlow v3 is already a curated, domain-standardised 53-feature set. Running 6 selectors across 6 graphs wastes compute. **Retained:** All non-ID features (F1), collinearity pruning (F2), and v3 temporal-group ablation (F6). |
| **Raw-IP shortcut sweeps** (Stage A) | Arp et al. (USENIX Security 2022); Lo et al. (2022) | Memorising raw IP addresses is a known spurious shortcut in testbed NIDS datasets. **Retained:** Anonymised/hashed host identities enforced by default from Step 1. |
| **Full weight-regularisation grid (SI, LwF) in Class-Incremental S2** (Stage D) | van de Ven & Tolias (2019); Masana et al. (2022) | Pure weight-regularisation consistently fails in class-incremental scenarios without replay. **Retained:** EWC (standard baseline) and TWP (graph-specific regularisation) as reference points. |
| **Gradient $\times$ Input explainer** (Stage E) | Sundararajan et al. (2017); Adebayo et al. (2018) | Raw Gradient $\times$ Input violates sensitivity/completeness axioms that Integrated Gradients satisfies. **Retained:** Integrated Gradients (feature), GNNExplainer (structure), and Permutation/Occlusion (faithfulness). |

**Novelty statement (to be confirmed by systematic literature search before submission):** The combination of topology-controlled graph-suitability testing, chronological continual evaluation with asymmetric attack/benign forgetting, a 2×2 weight-vs-policy GNN explanation-drift decomposition against noise floors, and drift-guided label-budget allocation on NetFlow v3 has not been shown in the sources reviewed so far.

---

## 4. Research Questions and Hypotheses

| # | Research question | Hypothesis |
|---|---|---|
| RQ1 | On NetFlow v3, which graph constructions and feature configurations give a GNN a measurable advantage over tabular models on the same flow features? | At least one construction beats tabular models with engineered host aggregates; several fail once topology and IP identity are controlled |
| RQ2 | Which actionable GNN task formulation stays reliable under chronological streaming and supports detection of multi-hop attack chains? | Edge classification is most reliable; subgraph/chain formulations add value specifically for multi-stage attacks |
| RQ3 | Which continual-learning strategies and graph-update policies best balance **attack stability** (low forgetting) and **benign plasticity** (low FPR under drift) under realistic budgets? | Replay beats regularisation; neighbourhood replay preserves attack stability while sliding-window expiry improves benign plasticity |
| RQ4 | Does explanation drift across updates exceed the noise floor, is it driven by **weight updates** or **graph-update policies**, and does attribution shift onto NetFlow v3 temporal features? | Drift exceeds the floor for old attacks after new classes arrive; structural drift is dominated by graph-update policy changes; updates cause measurable shifts in temporal-feature reliance |
| RQ5 | Does label-free explanation drift predict forgetting early enough to schedule updates and prioritise flows under a tight (5%–20%) SOC label budget? | Drift on unlabelled recent traffic leads F1 drops by at least one period and outperforms random/uncertainty sampling under a 5% label budget |

---

## 5. Study Design Overview

```
NetFlow v3 audit, clean & default IP anonymisation
        |
Stage A: graph suitability (RQ1)  -->  freeze graph + feature config
        |
Stage B: actionable task choice + chain test (RQ2)  -->  freeze task
        |
Stage C: realistic stream protocol (periods, label delay, 5%/20% label budget, memory budget)
        |
Stage D: continual methods + graph-update policies (RQ3: attack stability vs. benign plasticity)
        |
Stage E: XAI drift (2x2 weight vs. policy decomposition + v3 temporal shift + noise floors) (RQ4)
        |
Stage F: drift as an update & label-selection signal (RQ5)  -->  custom algorithms C1-C4 (only if triggered)
```

Each stage freezes its decisions before the next begins. Hypotheses and thresholds are written down before results are seen.

---

## 6. Data

| Dataset | Role | Notes |
|---|---|---|
| NF-UNSW-NB15-v3 | Primary | Benign plus nine attack categories; temporal features |
| NF-CSE-CIC-IDS2018-v3 | Primary | Large, multi-day, scripted attack schedule |
| NF-ToN-IoT-v3 | Replication only, after protocol freeze | Ten categories; checks generalisation |
| NF-BoT-IoT-v3 | Excluded | Limited attack diversity; weak continual structure |

**Rules:** Duplicates removed before splitting; host IPs anonymised/hashed per window or episode by default (citing Arp et al., 2022); all fitting (scalers, collinearity pruning, class weights) uses the first training period only; no shuffling across time; every test evaluation is logged.

---

## 7. Stage A: Graph Suitability (RQ1)

### 7.1 Graph constructions tested

| ID | Name | Nodes | Edges |
|---|---|---|---|
| G1 | Host graph | Anonymised IP addresses | Flows (E-GraphSAGE style) |
| G2 | Endpoint graph | (Anonymised IP, service port) pairs; ephemeral ports collapsed | Flows |
| G3 | Flow graph | Flows | Links between flows sharing an endpoint within time gap $\Delta$ |
| G4 | Windowed host graph | Anonymised IP addresses | Flows inside a time window, $\Delta \in \{1, 5, 15\text{ min}\}$ |
| G5 | Host-service heterogeneous graph | Hosts and services | Typed edges (connects-to, uses-service) |
| G6 | Chain graph | Flows | Directed link $A \to B$ if $A$'s destination is $B$'s source and $B$ starts within $\tau \in \{30\text{ s}, 2\text{ min}, 10\text{ min}\}$ of $A$ |

### 7.2 Features tested

**Node features:** N0 constant; N1 structural (in/out degree, unique peers, unique ports); N2 aggregated flow statistics (bytes, packets, duration, flags); N3 N2 plus timing (activity span, burstiness).

**Edge features (from the standardised 53 NetFlow v3 features; identifiers removed—IPs, ephemeral ports, and absolute timestamps kept out of inputs):**

| ID | Configuration | Rationale |
|---|---|---|
| F1 | All non-identifier NetFlow v3 features | Standardised domain baseline (Sarhan et al., 2022; Luay et al., 2025) |
| F2 | Variance filter + correlation pruning ($r > 0.95$) | Removes redundant/collinear features that destabilise attributions |
| F6 | F1 minus the NetFlow v3 temporal feature group | Direct ablation isolating the value of the v3 temporal additions |

*(Note: Exhaustive MI, permutation, and L1 feature-selection sweeps are omitted per Section 3.2.)*

### 7.3 Suitability tests

| Test | Question answered |
|---|---|
| T1 Homophily & neighbourhood purity | Do connected flows share labels? |
| T2 Graph gain | Does the GNN beat XGBoost/MLP on identical edge features? |
| T3 Topology-destroyed control | Does performance hold under degree-preserving rewiring? If yes, topology is unused |
| T4 Engineered-neighbourhood baseline | Does the GNN beat a tabular model given hand-built per-host rolling aggregates? |
| T5 Identity-shortcut safeguard | Enforced by design via default IP anonymisation (Arp et al., 2022); verified by checking zero attribution on host-ID proxies |
| T6 Temporal stability | How do density, degree distribution, and class mix change across periods? |
| T7 Cost | Graph size, memory, and build time per window |

**Decision rule:** A construction is suitable only if it beats T4 with a confidence interval clear of zero and survives T3 (topology-destroyed control).

---

## 8. Stage B: Actionable Task Choice and Attack Chains (RQ2)

### 8.1 Tasks compared

| Task | Prediction unit | Label source | Operational use |
|---|---|---|---|
| Edge classification | Flow | Native flow label | Per-flow alert; finest granularity (primary) |
| Node classification | Host | Derived: host is malicious if it sources attack flows in the window | Host triage / quarantine |
| Subgraph classification | $k$-hop neighbourhood or chain | Derived from member flow labels | Campaign-level alert |

*(Whole-window graph classification is excluded per Section 3.2 due to established operational non-actionability in SOC workflows.)*

**Selection criteria:** Reliability under chronological split, label availability, class balance, alert actionability, compute cost, and explainer compatibility.

### 8.2 Attack-chain evaluation (exploratory)

Real attacks pass through intermediate hosts, but NetFlow v3 does not label multi-stage chains. The chain study is therefore proxy-based and reported as exploratory:

1. **Prevalence check:** Count stepping-stone patterns (a victim host becomes a source within $\tau$). If rare, chain claims are scoped accordingly.
2. **Ground-truth campaigns:** Where each dataset's published attack schedule and IP roles allow, define campaigns; otherwise use proxy labels.
3. **Chain-awareness test:** Compare 1-, 2-, and 3-hop message passing, G1 vs. G6, and edge vs. subgraph tasks on later-stage flows.
4. **Chain quality:** Path purity (share of attack flows on recovered chains), campaign recall, and detection of the *second* stage when the first is hidden.

---

## 9. Stage C: Realistic Continual Protocol

| Element | Setting |
|---|---|
| Stream | Chronological periods; $K \in \{5, 10\}$ (coarse and fine update cadence) |
| Evaluation | Test-then-train: score the next period, then update |
| Validation | Last 20% of the current period, time-ordered |
| Frozen preprocessing | Fitted on the first period only |
| Label delay | 0 or 1 period |
| Label budget | $\{100\%, 20\%, 5\%\}$ of flows in the period (models SOC analyst capacity) |
| Memory budget | Replay buffer $\{0, 1\text{k}, 5\text{k}, 20\text{k}\}$ items |
| Compute budget | Update wall-clock time and peak memory recorded per period |

### Scenarios

| ID | Scenario | What changes |
|---|---|---|
| S1 | Traffic drift | Same classes, evolving benign and attack traffic |
| S2 | Emerging attacks | New attack classes appear (class-incremental; output head expands) |
| S3 | Recurring attacks | Attack classes disappear and return in later periods |

### Graph-update policies (what the model sees after each update)

| ID | Policy |
|---|---|
| U1 | Rebuild from current period only |
| U2 | Cumulative graph (all history) |
| U3 | Sliding window with edge expiry, $\text{TTL} \in \{1, 3, 6\text{ periods}\}$ |
| U4 | Incremental: append new edges, carry node state forward |
| U5 | Replay-subgraph memory: store $k$-hop neighbourhoods of exemplars |

---

## 10. Stage D: Models and Continual Methods (RQ3)

### 10.1 GNN models and parameters

| Model | Role | Parameters tried |
|---|---|---|
| E-GraphSAGE | Primary; edge classification | Layers $\{1, 2, 3\}$; hidden $\{64, 128, 256\}$; aggregator $\{\text{mean}, \text{max}\}$; dropout $\{0.1, 0.3, 0.5\}$; lr $\{10^{-3}, 5\times 10^{-4}\}$; fan-out $\{10\text{-}10, 25\text{-}10\}$ |
| E-GAT (GATv2 with edge features) | Attention comparison | Layers $\{1, 2, 3\}$; heads $\{2, 4, 8\}$; hidden $\{64, 128\}$ |
| GINE | Expressiveness comparison | Layers $\{2, 3\}$; hidden $\{64, 128\}$; MLP depth $\{2, 3\}$ |
| Heterogeneous SAGE (relational) | For G5 only | Layers $\{2, 3\}$; hidden $\{64, 128\}$ |
| TGN (optional extension) | Streaming/memory comparison | Memory dim $\{64, 128\}$; time-encoder dim $\{16, 32\}$ |

**Common settings:** Class-weighted loss vs. logit-adjusted loss; balanced sampling on/off; 30 random-search trials per model on the first period only; hyper-parameters then frozen; 5 seeds (10 for noise-floor runs).

### 10.2 Continual methods

| Family | Method | Parameters tried |
|---|---|---|
| Reference | Frozen (train once, never update) | none |
| Reference | Naive fine-tuning (lower bound) | epochs $\{1, 3, 5\}$; update lr $\{10^{-3}, 10^{-4}\}$ |
| Reference | Sliding-window retrain from scratch | window $W \in \{1, 3\}$ periods |
| Reference | Joint retrain on all history (upper bound) | none |
| Regularisation | EWC (standard reference) | $\lambda \in \{10, 100, 10^3, 10^4\}$ |
| Regularisation | TWP (graph topology-aware weight preservation) | $\lambda \in \{10, 100, 10^3, 10^4\}$ |
| Replay | Random reservoir replay | buffer $\{1\text{k}, 5\text{k}, 20\text{k}\}$; replay ratio $\{0.25, 0.5, 1.0\}$ |
| Replay | Class-balanced replay | same grid |
| Replay | Herding / $k$-center selection | same grid |
| Replay | DER++ (logit replay) | $\alpha, \beta \in \{0.1, 0.5, 1.0\}$ |
| Graph-specific | ER-GNN (verify citation) | selection $\{\text{coverage}, \text{mean-feature}, \text{influence}\}$; buffer grid |

*(SI and LwF are omitted from the S2 class-incremental grid per Section 3.2; EWC and TWP serve as the regularisation benchmarks.)*

Every method is evaluated under each applicable graph-update policy (U1–U5) in scenarios S1–S3, reporting **Attack Stability** and **Benign Plasticity** separately (Section 13).

### 10.3 Custom algorithms (built only if their trigger fires)

| ID | Name | Idea | Trigger from results |
|---|---|---|---|
| C1 | Topology-Aware Replay (TAR) | Replay attack flows together with their $k$-hop neighbourhoods | Flow-level replay loses to subgraph replay, or attack forgetting traces to lost context |
| C2 | Explanation-Guided Replay (XGR) | Prioritise replay items with the most unstable attributions | Per-item drift correlates with later attack forgetting |
| C3 | Attribution-Consistency Regulariser (ACR) | Penalise attribution change on **attack** replay anchors during updates (while allowing benign plasticity) | Attack drift is high while accuracy holds, or drift precedes forgetting |
| C4 | Drift-Triggered Update & Budget Scheduler (DTUS+) | (a) Trigger updates when label-free drift exceeds a noise-calibrated threshold; (b) under 5%/20% label budgets, allocate analyst queries to flows with highest explanation drift (compared against Random and Prediction-Entropy sampling) | Label-free drift predicts F1 drops with lead time, or high-drift flows yield higher information gain under tight label budgets |

---

## 11. Stage E: Explanation Drift and Reliability (RQ4, RQ5)

### 11.1 Explainers

| Explainer | Purpose | Parameters tried |
|---|---|---|
| Integrated Gradients (IG) | Primary feature attribution | Baseline $\{\text{zeros}, \text{train median}, \text{benign median}\}$; steps $\{32, 64, 128\}$ |
| GNNExplainer | Structural attribution (edge and feature masks) | Mask size $\{5, 10, 20\text{ edges}\}$; epochs $\{100, 200\}$ |
| Permutation / occlusion | Model-agnostic faithfulness reference | Repeats $\{10, 30\}$ |

*(Gradient $\times$ Input is omitted per Section 3.2 in favour of axiomatic Integrated Gradients.)*

### 11.2 What is measured

| Drift dimension | Definition | Measure |
|---|---|---|
| **Feature drift** | Change in which flow features drive predictions | Top-$k$ rank overlap, Spearman rank correlation per class |
| **Structural drift** | Change in which neighbours and hops matter | Edge-mask Jaccard/L1 shift; attribution share by hop |
| **2×2 Weight-vs-Policy Decomposition** | Isolates the cause of drift on fixed anchor flows at update $t \to t+1$: (1) **Weight-Induced Drift** = $f_{t+1}(G_t)$ vs. $f_t(G_t)$; (2) **Policy-Induced Drift** = $f_t(G_{t+1})$ vs. $f_t(G_t)$; (3) **Total Drift** = $f_{t+1}(G_{t+1})$ vs. $f_t(G_t)$ | Share of total drift attributable to weight updates vs. graph-update policy changes |
| **NetFlow v3 Temporal Attribution Shift** | Change in total attribution mass assigned to the NetFlow v3 temporal feature group across periods | $\Delta$ temporal attribution share per class (tracks over-reliance on fragile timing/burstiness features) |
| **Asymmetric Drift (Attack vs. Benign)** | Drift computed separately for historical attack anchors vs. benign traffic anchors | Attack attribution stability vs. benign attribution adaptation |
| **Global vs. Local drift** | Class-level profile shift vs. per-anchor shift on fixed flows | Profile distance per class; per-anchor distance (split by prediction flip vs. no-flip) |

Drift is compared against (a) the previous period's model, (b) the jointly trained offline upper bound (as in CLEX), and (c) the noise floors below. Anchor flows are fixed per class and period before updates so input distribution shifts cannot confound anchor drift.

### 11.3 Reliability checks

| Check | Purpose |
|---|---|
| Continuation null | Continue training the same model on the same data with no new information; drift above this counts as real |
| Seed null | Retrain with new random seeds; conservative upper noise reference |
| Faithfulness | Deletion/insertion and comprehensiveness/sufficiency curves |
| Sanity tests | Parameter randomisation and label randomisation (Adebayo et al., 2018) |
| Explainer agreement | Rank agreement across IG, GNNExplainer, and Permutation/Occlusion |
| Baseline sensitivity | IG stability across baselines and integration step counts |
| Shortcut audit | Verify zero/minimal attribution on residual identifier proxies |
| Downstream validity | Does label-free drift predict forgetting (lead-lag correlation) or outperform Uncertainty Sampling under a 5% label budget? |

---

## 12. Baselines (Consolidated)

| Purpose | Baselines |
|---|---|
| No-graph detection | XGBoost (depth $\{4, 6, 8\}$; trees $\{200, 500\}$; lr $\{0.05, 0.1\}$), Random Forest (300 trees), MLP (hidden $\{128, 64\}$) |
| Graph value | XGBoost + engineered rolling host aggregates (T4); topology-rewired GNN (T3) |
| Prior graph NIDS | E-GraphSAGE as published, reproduced under our chronological split with anonymised IPs |
| Update bounds | Frozen, naive fine-tuning, sliding-window retrain, joint retrain |
| Continual learning | EWC, TWP, random/balanced/herding replay, DER++, ER-GNN |
| Label-budget selection (5%/20%) | Random sampling, Uncertainty sampling (prediction entropy) |
| Explanation | Seed-null, continuation-null, randomised-model sanity baseline |

---

## 13. Metrics and Statistics

- **Detection:** Macro-F1 per period, per-class recall (especially rare attack classes), AUPRC, false-positive rate (FPR) at fixed recall.
- **Asymmetric Continual Metrics:**
  - **Attack Stability:** Attack-only Backward Transfer ($\text{BWT}_{\text{attack}}$), rare-attack recall retention, time to recover after a new attack class appears.
  - **Benign Plasticity:** Benign FPR stability across traffic-drift periods, Forward Transfer ($\text{FWT}$), and Benign-only drift rate.
- **Cost:** Update wall-clock seconds, peak memory, replay buffer size, analyst label budget consumed.
- **Explanation:** Feature, structural, 2×2 weight-vs-policy, and v3 temporal-share drift (Section 11.2), normalised against noise floors; reliability scores (Section 11.3).
- **Statistics:** Mean $\pm$ standard deviation over 5 seeds (10 for noise floors), paired bootstrap confidence intervals, Wilcoxon signed-rank test with Holm correction; effect sizes reported alongside $p$-values.
- **Test-set discipline:** Strict test-evaluation log; no hyper-parameter tuning on test periods.

---

## 14. Possible Outcomes and What Each Means

### RQ1: Graph suitability
| Outcome | Interpretation | Consequence |
|---|---|---|
| Some construction beats T4 and passes T3 | Graph structure adds genuine propagation value | Freeze it; recipe becomes a core contribution |
| No construction beats tabular baselines | Flow features already capture the signal | Report as a negative suitability finding; continue continual study on the best graph with this caveat |
| Gain only from aggregated node features, not message passing | GNN reproduces engineered host aggregates | Reframe claim: graph value is feature aggregation, not learned propagation |
| Gain only in one dataset | Dataset-specific topology | Report per dataset; verify on NF-ToN-IoT-v3 replication |

### RQ2: Actionable task and chains
| Outcome | Consequence |
|---|---|
| Edge classification best and stable | Use as primary; node/subgraph reported as complements |
| Node or subgraph beats edge on multi-stage attacks | Recommend a two-level system (flow alert + campaign alert) |
| Stepping-stone patterns rare | Scope chain claims to observed prevalence; no overclaiming |
| Multi-hop depth helps chains but hurts general accuracy | Report the trade-off; recommend depth per task |

### RQ3: Continual learning, policies, and asymmetric forgetting
| Outcome | Consequence |
|---|---|
| Replay dominates; neighbourhood replay beats flow replay | C1 (TAR) justified and built |
| Sliding-window policy (U3) beats cumulative (U2) on Benign FPR | Confirms that controlled benign forgetting (plasticity) reduces false alarms; report optimal TTL |
| Cumulative graph (U2) wins accuracy but cost explodes | Report the accuracy–FPR–cost frontier |
| Frozen model beats updated models under label delay | Updates can harm under noisy/delayed labels; "when to update" becomes central |

### RQ4: Explanation drift, 2×2 decomposition, and v3 temporal shift
| Outcome | Consequence |
|---|---|
| Drift stays within noise floors | Explanations are stable under updates; C2–C4 dropped |
| **Policy-induced drift** dominates **weight-induced drift** | Graph-update policy—not the CL optimiser—drives explanation instability; strongly supports C1 and policy-aware updating |
| **Weight-induced drift** dominates **policy-induced drift** | Continual optimiser drives instability; supports C2/C3 |
| Attribution shifts heavily onto v3 temporal features over time | Reveals temporal-feature over-reliance under drift; motivates feature-group regularisation |
| Drift is concentrated only where predictions flip | Drift reflects errors rather than independent change; reported separately |

### RQ5: Drift as an update and label-budget signal
| Outcome | Consequence |
|---|---|
| Drift leads forgetting and beats Uncertainty Sampling at 5% label budget | Build and validate full C4 (DTUS+) |
| Drift does not lead forgetting, *but* beats Random/Uncertainty for 5% label selection | Reframe C4 as an explanation-drift active label allocator for SOCs |
| No advantage over confidence/entropy monitoring | Report clean negative result: explanation drift is diagnostic only, not a practical operational trigger |

### Overall paper cases
| Case | Combination | What the paper claims |
|---|---|---|
| Best | Graph helps; asymmetric replay/policy wins; 2×2 drift above noise and actionable for scheduling/labelling | Full recipe: graph design, asymmetric update policy, 2×2 drift diagnostics, and drift-guided scheduler/allocator |
| Mixed | Graph helps; drift is diagnostic (weight vs. policy insights) but not predictive | Update-policy recommendations + validated 2×2 GNN drift protocol and v3 temporal analysis |
| Cautionary | Graph adds little over T4 | Evidence on when GNNs are unnecessary on NetFlow v3, plus continual and drift findings on the best available graph |

Every case yields a publishable, rigorous result.

---

## 15. Threats to Validity

| Threat | Mitigation |
|---|---|
| Synthetic testbed datasets; noisy labels | Audit, duplicate removal, per-class reporting; replication on NF-ToN-IoT-v3 |
| Temporal leakage | Frozen preprocessing on period 1, strict chronological splits, Arp et al. checklist |
| IP identity shortcuts | Default IP anonymisation from Step 1 + shortcut attribution audit |
| No true attack-chain labels | Proxy evaluation, prevalence reporting, explicit exploratory framing |
| Unreliable explainers | Sanity, faithfulness, and cross-explainer agreement checks; continuation/seed noise floors |
| Hyper-parameter bias | Tuning on period 1 only, frozen afterwards; equal tuning budget across methods |
| Scale limits on large datasets | Neighbour sampling; documented subsampling rules applied before splitting |

---

## 16. Execution Order

| Step | Content | Exit condition |
|---|---|---|
| 1 | Clean, audit, and anonymise IPs on NetFlow v3 | Duplicates, labels, time ordering, and anonymisation verified |
| 2 | Tabular baselines (including T4 rolling aggregates) | Non-graph ceiling established |
| 3 | Stage A suitability (G1–G6, F1/F2/F6, T1–T7) | Graph and feature configuration frozen |
| 4 | Stage B actionable tasks (Edge/Node/Subgraph) and chains | Task frozen |
| 5 | Stage C protocol (S1–S3, 5%/20% label budgets) and noise floors | Protocol frozen; continuation and seed nulls computed |
| 6 | Stage D continual comparison (Attack Stability vs. Benign Plasticity) | Ranked methods and graph-update policies |
| 7 | Stage E XAI drift (2×2 weight-vs-policy decomposition + v3 temporal shift) | Reliable explainer chosen; drift sources quantified |
| 8 | Stage F signal test (scheduling + 5% label-budget allocation) & C1–C4 | Only triggered algorithms built and compared |
| 9 | Replication on NF-ToN-IoT-v3 and manuscript drafting | Third-dataset check complete; final tables generated |

---

## 17. Expected Contributions

1. **Controlled Graph-Suitability Protocol:** A rigorous method for deciding whether and how to build graphs from NetFlow v3, separating true message-passing value from engineered host aggregates and IP shortcuts.
2. **Actionable Task & Chain Analysis:** A chronological comparison of flow, host, and subgraph tasks, including an exploratory multi-hop attack-chain evaluation.
3. **Asymmetric Continual GNN-NIDS Benchmark:** A realistic continual protocol with graph-update policies (U1–U5) and label budgets, explicitly evaluating **attack stability** versus **benign plasticity**.
4. **2×2 GNN Explanation-Drift Protocol:** A noise-calibrated protocol that decouples **weight-induced** from **policy-induced** explanation drift and tracks attribution shifts onto NetFlow v3 temporal features.
5. **Operational Drift Utility:** Empirical evidence on whether label-free explanation drift can schedule updates and allocate scarce (5%–20%) SOC analyst labelling budgets, alongside any triggered custom algorithms (C1–C4).
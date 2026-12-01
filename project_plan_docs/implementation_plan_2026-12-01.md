# Code-Writing Plan: Seven Stage Notebooks (UNSW-First)

**Status:** planning only. No code or notebooks changed.
**Scope:** one committed Jupyter notebook per stage, immutable artifact handoff, first execution uses `unsw_v3` only.
**Sources:** `AGENTS.md`, `project_plan_docs/gnn_continual_nids_study_plan_v2_0.md`, stage guides 1-7.
**Decision locked:** first run is Stage 1 on `unsw_v3` only. CIC-IDS2018 and ToN-IoT come after the UNSW slice is frozen and reviewed.

---

## 0. Non-negotiables

1. One notebook per stage under `code/`; no committed sidecar `.py` files. Shared code is exported by the notebook into `artifacts/stageN/` and imported by later notebooks (the existing `stage1_loader.py` pattern).
2. Prior-stage artifacts are read-only. No stage edits an earlier stage's output.
3. Every stage ends with an automated exit gate cell, a manifest, a figure manifest, a results row in `results/stageN_*.csv`, and a review.
4. Every fitted statistic, scaler, encoder, threshold, and hyperparameter is fit on Period-1 train only; P3-P5 stay quarantined until the stage that is allowed to use them.
5. All seeds are fixed (python, numpy, torch, cuda); seeds are part of the result row.
6. Reported figures are generated from saved result tables/artifacts, never from hard-coded numbers.
7. A figure without a stated claim is not generated. No pie charts, no 3D, no radar charts, no chartjunk.
8. UNSW first. Do not run CIC-IDS2018 or ToN-IoT until the UNSW stage results have passed review.

---

## 1. Execution order

| Sprint | Notebook | Dataset / cadence | Seeds | Gate before next sprint |
|---|---|---|---|---|
| S1 | `code/stage1-data-foundation-unsw-v3.ipynb` | `unsw_v3`, K=5 first, K=10 after review | 1 | Stage 1 exit gate + leakage review |
| S2 | `code/stage2-graph-suitability.ipynb` | `unsw_v3`, K=5 | 5 | Frozen `G*, F*, N*, loss, node scaler` |
| S3 | `code/stage3-actionable-tasks.ipynb` | `unsw_v3`, K=5 | 5 | Frozen `primary_task, L*, anchor_unit` |
| S4 | `code/stage4-continual-protocol.ipynb` | `unsw_v3`, K=5; K=10 after review | 5 eval, 10 nulls | Frozen streams, budgets, U1-U5, anchors, P1 hparams, floors |
| S5 | `code/stage5-continual-learning.ipynb` | `unsw_v3`, K=5 | 3-seed pilot, 5 final | Frozen TTL*, method families, Tier-1 panel |
| S6 | `code/stage6-explanation-drift.ipynb` | `unsw_v3`, K=5 | 3-seed pilot, 5 final | XAI reliability gate + 2x2 decomposition |
| S7 | `code/stage7-drift-utility.ipynb` | `unsw_v3`, K=5 | 5 | Trigger matrix + UNSW paper-case synthesis |

The UNSW slice is complete only after S7 review. CIC-IDS2018 then repeats the frozen pipeline; ToN-IoT is the final replication. No stage may silently expand to the full guide grid. Each stage starts with a 1-5% smoke run, reports a small table, and asks whether to scale (AGENTS exploration budget).

---

## 2. Resource-optimization contract

### 2.1 Sources checked

- PyTorch performance tuning guide: <https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html>
- PyTorch AMP (`autocast`, `GradScaler`): <https://docs.pytorch.org/docs/stable/amp.html>
- PyTorch activation checkpointing: <https://pytorch.org/blog/activation-checkpointing-techniques/>
- PyTorch DataLoader / pinned memory: <https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html>
- PyG mini-batching and `LinkNeighborLoader`: <https://pytorch-geometric.readthedocs.io/en/latest/advanced/batching.html>, <https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.loader.LinkNeighborLoader.html>
- PyG memory-efficient aggregations (`SparseTensor`): <https://pytorch-geometric.readthedocs.io/en/latest/advanced/sparse_tensor.html>
- PyG `GNNExplainer`: <https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.explain.GNNExplainer.html>
- NVIDIA PyG `torch.compile` guide (dynamic-shape recompiles, graph breaks): <https://docs.nvidia.com/sdgm/research/engineering-guides/pyg-compile-guide>
- XGBoost GPU: <https://xgboost.readthedocs.io/en/stable/gpu/index.html>
- PyArrow `ParquetFile` / `iter_batches`: <https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html>
- Kaggle notebook limits: <https://www.kaggle.com/docs/notebooks>

### 2.2 Processing techniques

Apply and measure these in every stage that loads or transforms data:

- Read Parquet with column projection and row-group batches (`pyarrow.parquet.ParquetFile.iter_batches`, `columns=...`); never load a full stage artifact if a slice is needed.
- Prefer `pyarrow` tables/compute over `to_pandas()` for numeric filtering, then convert only the needed columns.
- Downcast to `float32`; use `category`/dictionary encoding for attack strings and protocol fields; drop unused columns before conversion.
- Use `memory_map=True` for large read-only files when it helps; use `pre_buffer=False` when memory is the binding constraint.
- For Stage 1, keep the external chronological sort/dedup; process in buckets; release arrays with `del` + `gc.collect()`.
- For large arrays use `np.memmap` or the existing `iter_stage1_features` streaming loader instead of dense copies.
- Vectorize: `np.unique`, `searchsorted`, `bincount`, `scatter_add_`; avoid per-row Python loops and `DataFrame.apply`.
- Cache expensive intermediate structures (dedup hashes, graph edges, node scalers, anchor slices) in artifacts, keyed by dataset/K/seed.
- Measure peak RSS (`psutil.Process().memory_info().rss`) and wall time per phase; write both to the results row.

### 2.3 Training techniques

Evaluate every applicable technique, keep it only if it reduces resources without changing results beyond tolerance, and record the decision:

- Full-batch GNN vs `LinkNeighborLoader`/`NeighborLoader` with `num_neighbors=[25,10]`; choose by measured VRAM. For UNSW, full-batch is the default candidate; switch to sampling if it does not fit.
- `trim_to_layer` and `SparseTensor` aggregations when using multi-hop sampling.
- AMP: `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` on CUDA; `bfloat16` only where supported; no AMP on CPU.
- Gradient accumulation when a larger effective batch is needed than VRAM allows; do not change the optimizer schedule silently.
- Activation checkpointing only for deeper models (L=3) or memory-bound stages.
- `torch.compile` only after a benchmark; use dynamic shapes and guard against recompilation (NVIDIA PyG guide). If it does not beat eager on the actual model, disable it and record why.
- `optimizer.zero_grad(set_to_none=True)`, fused `AdamW` on CUDA, `torch.inference_mode()` for evaluation, no `.item()`/`.cpu()` inside training loops.
- Pin memory, `non_blocking=True`, `num_workers>0`, `persistent_workers=True`, `prefetch_factor>1` for mini-batch loaders; preload static tensors to the GPU where memory permits.
- Avoid host-device synchronization in metric accumulation; accumulate on GPU and transfer once per epoch.
- Early stopping on the frozen validation split; freeze the backbone for linear probes where the protocol calls for it; share weights across heads where possible.
- XGBoost: `device="cuda"`, `tree_method="hist"`, `QuantileDMatrix`, `inplace_predict`; CPU fallback with `n_jobs` set.
- Profile with `torch.profiler` / `torch.cuda.memory_summary()` before optimizing blindly; log the bottleneck.

### 2.4 XAI techniques

- Integrated Gradients: batch anchors, 32 steps for search and 64 for final tables, convergence check on a subset; freeze model parameters and differentiate only w.r.t. inputs.
- GNNExplainer: k-hop subgraph around the anchor, 100 epochs, subset of anchors; never run it on the full graph.
- Cache attributions in `float16` keyed by `(run_id, period, anchor_id, explainer, config)`; recompute only when the key changes.
- Reuse the 2x2 cells: `Phi11(p-1 -> p)` is the next `Phi00`; assert cache equivalence instead of recomputing.
- Structural drift on sparse edge masks keyed by immutable `flow_id`; never build dense N x N matrices.
- Reliability checks (sanity, faithfulness) run on the smallest anchor subset that supports the claim, then the full panel only for the final table.

### 2.5 Kaggle execution

- Kaggle GPU sessions are short (interactive about 9 h, background about 12 h); GPU quota is limited. Use a checkpoint every epoch and every period; write resumable state to `/kaggle/working` and scratch to `/kaggle/temp`.
- One kernel at a time. Shard Stage 6/7 by scenario/policy and resume from caches.
- Set `enable_gpu`, `enable_internet`, and `dataset_sources` explicitly. Enable internet only if PyG must be installed; pin the version to the local venv.
- Pull outputs to `runs/<kernel-name>/` and copy only the needed artifacts into `artifacts/`; never re-upload raw IP data.

### 2.6 Optimization ledger

Every stage writes `artifacts/stageN/{dataset_id}/optimization_report.json` with one row per technique:

```text
{technique, applicable, applied, reason_if_skipped, metric_before, metric_after, time_delta, memory_delta}
```

A technique marked applicable but not applied requires a measured reason. This report is part of the exit gate. "Apply all" means evaluate all applicable techniques and keep the ones that help; forcing AMP on a CPU or `torch.compile` on a graph-breaking model would be a regression, not an optimization.

---

## 3. Figure contract

### 3.1 Style rules

- `matplotlib` with the Agg backend; 300 DPI PNG and vector PDF; `constrained_layout=True`; close every figure.
- Okabe-Ito colorblind-safe palette; fixed semantics across all stages: benign = blue, attack = vermillion, CI = gray band, highlight = black.
- Panel labels (a), (b), bold; titles state the finding, not the plot type; axis labels include units; log scale for heavy tails; annotate n, seeds, dataset, K, scenario.
- Comparison figures use dot-and-whisker or paired dumbbell/forest plots with 95% bootstrap CI, not bare bars.
- Distributions use ECDF or violin; matrices use annotated heatmaps; trade-offs use Pareto scatter; time series use lines with CI bands; large point clouds use hexbin/2D histogram, never a raw million-point scatter.
- Every figure has `figure_id`, `claim`, `source_table`, `main_or_appendix`, and a draft caption in `figure_manifest.csv`; source plotting data is saved under `figures/{main,appendix}/data/`.
- The exit gate asserts that every expected `figure_id` exists and that its source table exists. A missing figure is a failure, not a silent skip.

### 3.2 Figure manifest schema

`figure_id, stage, dataset, cadence, claim, chart_type, source_table, main_or_appendix, path_png, path_pdf, caption`

### 3.3 Stage figure suites

#### Stage 1: data foundation and frozen preprocessing

| ID | Claim / question | Chart | Source |
|---|---|---|---|
| S1-F01 | Raw vs kept rows and duplicate rate per dataset | annotated bar | stats.csv |
| S1-F02 | Class imbalance before/after dedup | horizontal log bar | stats.csv |
| S1-F03 | Flow and attack rate over time with period and split boundaries | 2-panel line, log y | labels/timestamps |
| S1-F04 | Class composition per period for K=5, showing emerging/recurring classes | annotated heatmap | period_class_matrix |
| S1-F05 | Missingness, inf, and negative-value audit by feature | bar / heatmap | audit_report |
| S1-F06 | Raw vs signed-log vs robust-scaled distributions for representative features | ECDF small multiples | X_raw/X_scaled sample |
| S1-F07 | Period-1-train vs Period-5 standardized mean shift by feature, temporal group highlighted | dot plot | drift stats |
| S1-F08 | Correlation pruning: before/after F2 mask | annotated heatmap + dropped-feature bar | corr matrix |
| S1-F09 | Host/endpoint degree distributions and adjacent-period host Jaccard | CCDF + line | topology |
| S1-F10 | Split integrity: period/split timeline and train/val counts | 2-panel timeline/bar | labels |

Main: F01-F04, F07, F09. Appendix: F05, F06, F08, F10.

#### Stage 2: graph suitability

| ID | Claim / question | Chart | Source |
|---|---|---|---|
| S2-F01 | Tabular ceilings: XGB/RF/MLP/XGB-T4 by F1/F2/F6 | dot-and-whisker | tabular_baselines |
| S2-F02 | Graph x feature comparison with CIs | annotated heatmap + marginal dots | suitability_results |
| S2-F03 | Homophily T1 raw and class-adjusted per graph | dot/line | T1 metrics |
| S2-F04 | T3 topology-destroyed control: original vs rewired | paired dumbbell + delta CI | T3 results |
| S2-F05 | Graph gain over T4 per graph/feature | forest plot | T4 vs GNN |
| S2-F06 | T5 identity control: global vs local IDs | paired dumbbell | T5 results |
| S2-F07 | Node-feature ablation N0-N3 and VRAM | 2-panel dot + bar | node ablation |
| S2-F08 | T6 temporal stability: degree, density, Jaccard, class mix | small multiples | T6 metrics |
| S2-F09 | T7 cost-accuracy Pareto | Pareto scatter | T7 metrics |
| S2-F10 | Per-class recall of best graph vs tabular | annotated heatmap | predictions |
| S2-F11 | Delta/tau sensitivity for G4/G6 | line with CI | sweep results |
| S2-F12 | Graph size, degree CCDF, edge expansion | CCDF + bar | graph stats |

Main: F01-F05, F07, F09, F10. Appendix: F03, F06, F08, F11, F12.

#### Stage 3: actionable tasks and chains

| ID | Claim / question | Chart | Source |
|---|---|---|---|
| S3-F01 | Task comparison: Macro-F1, AUPRC, FPR@95 for T-Flow/T-Host/T-Subgraph | dot-and-whisker | task_comparison |
| S3-F02 | Native vs flow-induced host/campaign aggregation | paired dumbbell | induced metrics |
| S3-F03 | Stepping-stone prevalence vs tau with chain gate | line/bar + threshold | chain_prevalence |
| S3-F04 | Hop-depth trade-off L=1,2,3 | line with CI | 3A results |
| S3-F05 | G1 vs G6 vs subgraph on campaign recall/purity/FPA10k | grouped dot | 3B results |
| S3-F06 | Hidden first-stage recall vs occlusion alpha | line | 3C results |
| S3-F07 | Chain purity vs campaign recall Pareto | Pareto scatter | 3B/3C |
| S3-F08 | Label multiplication factor by task | bar | label cost audit |
| S3-F09 | Compute cost per task: s/epoch, ms/10k, VRAM | grouped bar/log | T7 style |
| S3-F10 | Per-class recall for frozen task vs induced baseline | annotated heatmap | predictions |
| S3-F11 | Chain component size and depth distributions | log-log + bar | proxy chains |
| S3-F12 | Explainer readiness: IG gradient norms on P1 val anchors | ECDF/box | xai dry run |

Main: F01-F06, F08. Appendix: F07, F09-F12.

#### Stage 4: continual protocol and noise floors

| ID | Claim / question | Chart | Source |
|---|---|---|---|
| S4-F01 | Scenario class composition S1-S3 across periods | 3-panel heatmap | streams |
| S4-F02 | Test-then-train timeline with d=0/1, budgets, update points | timeline schematic | protocol config |
| S4-F03 | Label budget q_p(b) per period for 100/20/5% | line/bar | budget masks |
| S4-F04 | Graph-update policy edge/memory trajectory U1-U5, TTL | line/area | policy engine |
| S4-F05 | Anchor counts by group/period/degree tertile | bar | anchor manifest |
| S4-F06 | Noise-floor distributions with q95 bands per metric/group | ECDF/violin + bands | null distributions |
| S4-F07 | Continuation null vs seed null | z-score/CI plot | nulls |
| S4-F08 | IG baseline/step sensitivity | line with CI | reliability |
| S4-F09 | P1 hyperparameter search stability by backbone | dot/violin | tuning trials |
| S4-F10 | K=5 vs K=10 scaler parity | max-diff bar/ECDF | preprocessors |
| S4-F11 | Period class matrix with n_min threshold | annotated heatmap | audit |

Main: F01, F02, F04, F06. Appendix: F03, F05, F07-F11.

#### Stage 5: continual learning and graph-update policies

| ID | Claim / question | Chart | Source |
|---|---|---|---|
| S5-F01 | Attack stability vs benign plasticity Pareto | scatter + Pareto front | continual_results |
| S5-F02 | Methods x policies ASPS heatmap | annotated heatmap | continual_results |
| S5-F03 | Forgetting matrices for key methods/policies | annotated heatmaps | retro_forgetting |
| S5-F04 | Per-period trajectories for top methods/policies | line with CI | online_trajectories |
| S5-F05 | Rare-attack recall retention | dot plot | metrics |
| S5-F06 | U3 TTL sensitivity | line with CI | TTL runs |
| S5-F07 | Memory-accuracy Pareto over buffer budgets | Pareto scatter | budget runs |
| S5-F08 | Runtime and peak VRAM per method/policy | grouped bar/log | cost log |
| S5-F09 | Benign plasticity decomposition (FWT vs FPR) | scatter/dot | metrics |
| S5-F10 | Method-family comparison across scenarios | violin/box | aggregated |
| S5-F11 | Class-level final-period recall | annotated heatmap | predictions |
| S5-F12 | New-class recovery (ZSRR/T_rec) for S2 | line/bar | S2 results |
| S5-F13 | Tier-1 completeness and cost | table-style figure | checkpoint audit |

Main: F01-F07, F12. Appendix: F08-F11, F13.

#### Stage 6: explanation drift and 2x2 decomposition

| ID | Claim / question | Chart | Source |
|---|---|---|---|
| S6-F01 | Weight vs policy vs total drift with CIs | grouped dot + CI | drift_2x2 |
| S6-F02 | Share of drift attributed to weights vs policy | stacked bar | drift_2x2 |
| S6-F03 | Drift vs noise floor by metric and anchor group | z-score dot + q95 bands | drift/noise |
| S6-F04 | Temporal attribution share shift by class/period | line/heatmap | attributions |
| S6-F05 | Feature rank stability between periods | heatmap/line | feature drift |
| S6-F06 | Structural drift by policy/period | line | structural drift |
| S6-F07 | Attack vs benign anchor drift asymmetry | violin/ECDF | drift table |
| S6-F08 | Drift for prediction-flip vs no-flip anchors | paired dot | drift table |
| S6-F09 | Reliability: sanity and faithfulness checks | multi-panel curves | reliability report |
| S6-F10 | Explainer agreement matrix | heatmap | agreement |
| S6-F11 | IG baseline/step sensitivity | line | reliability |
| S6-F12 | Anchor drift trajectories | line/spaghetti | anchor trajectories |

Main: F01-F05, F07, F09. Appendix: F06, F08, F10-F12.

#### Stage 7: drift utility, C1-C4, replication

| ID | Claim / question | Chart | Source |
|---|---|---|---|
| S7-F01 | Trigger matrix C1-C4 with evidence statistics | annotated heatmap | trigger audit |
| S7-F02 | Label-free drift vs future forgetting / lead time | scatter + CCF | signal analysis |
| S7-F03 | 5%/20% label budget performance vs Random/Entropy/Oracle | dot-and-whisker | budget runs |
| S7-F04 | C1-C4 vs Stage 5 winners | paired dumbbell | custom results |
| S7-F05 | C1-C4 ablations | small multiples | ablations |
| S7-F06 | Update schedule: drift threshold/heartbeat decisions | timeline | schedule log |
| S7-F07 | Replication matrix UNSW/CIC/ToN | annotated heatmap | replication report |
| S7-F08 | Paper-case synthesis evidence | bar/decision panel | synthesis |
| S7-F09 | Cost: labels, GPU time, memory | grouped bar | cost log |
| S7-F10 | Effect sizes and Holm-corrected comparisons | forest plot | stats |
| S7-F11 | Drift-score trajectories behind triggers | line | monitoring drift |

Main: F01-F04, F06, F07, F10. Appendix: F05, F08, F09, F11.

---

## 4. Per-stage code-writing briefs

### 4.1 Stage 1 (first sprint, UNSW only)

**Notebook:** `code/stage1-data-foundation-unsw-v3.ipynb` (repair, do not rewrite from scratch).

**First actions:**
1. Download only the UNSW raw file into `data/raw/` (the `athena21/netflow-v3-datasets` archive; extract only `NF-UNSW-NB15-v3.csv`). Do not extract the other datasets yet.
2. Add a contract-test cell that reproduces the known `KeyError: '0'` from the in-memory `l7_freq_map` int keys versus the loader's `l7_map[str(k)]` lookup. Run it and confirm red.
3. Fix the key handling at one boundary only; rerun the test and confirm green. No unrelated refactor.
4. Set `RUN_DATASETS=["unsw_v3"]`, `K_LIST=[5]` for the first run, `SMOKE_FRAC=0.01` for smoke, `SEED=42`.
5. Replace the count-based 80/20 split with a timestamp-boundary split (no millisecond bisected), and log the count of model-identical train/val rows as a QA diagnostic. Do not silently change the global dedup key; report the residual.
6. Keep K=10 out of the first run. After review, rerun the same notebook with `K_LIST=[5,10]`.

**Cell plan:** config/path switch; schema + sanitisation; external sort/dedup; periods/splits; topology/anonymisation; P1-train-only preprocessing; streaming feature writer; figures; exit gate; results row.

**Optimization focus:** chunked pyarrow reads, column projection, float32, HMAC cache, out-of-core sort, `gc.collect`, peak-RSS logging, no dense copy of the full raw table.

**Figures:** S1-F01-F10.

**Smoke:** 1% of UNSW rows; all exit-gate assertions and all figures must run. Full run: UNSW only, K=5.

**Exit gate:** the 7 guide assertions plus the contract test, the l7 round-trip test, the timestamp-split assertion, and `figure_manifest.csv` completeness.

**Results row:** dataset, rows raw/kept, dup rate, d_F2/d_F6/d_temp, K, seed, runtime, peak RSS, artifact hashes.

**Review:** leakage review of the repaired notebook and the generated artifacts before Stage 2.

### 4.2 Stage 2

**Notebook:** `code/stage2-graph-suitability.ipynb`.
**Data:** `unsw_v3`, K=5, P1 train/val, P2 test; P3-P5 never touched.
**Cell plan:** load + assert; tabular ceilings XGB/RF/MLP/XGB-T4; zero-GPU graph builds G1-G6 and T1/T6/T7; 3-variant GPU pilot on 5% P1 (G1/G2/G4 x F2 x N0); scale decision; node-feature ablation N0-N3; full G x F comparison with T3/T4/T5; freeze recipe; figures; exit gate.
**Optimization focus:** XGBoost `device="cuda"`, `tree_method="hist"`, `QuantileDMatrix`; full-batch GNN first, `LinkNeighborLoader` if OOM; AMP fp16 + GradScaler; graph caching; node scaler P1-train only; profile time/VRAM.
**Figures:** S2-F01-F12.
**Smoke:** 5% P1; three graph variants only; report a table and stop for scale approval.
**Exit gate:** T4 causality mutation test, T3 degree preservation, T5 invariance, no P3-P5 evals, recipe schema, figure manifest.

### 4.3 Stage 3

**Notebook:** `code/stage3-actionable-tasks.ipynb`.
**Data:** Stage 1 + Stage 2 frozen recipe, UNSW, K=5.
**Cell plan:** load/assert; causal proxy chains and tests; prevalence/gate/tau*; T-Flow hop depth; T-Host windows; T-Subgraph ego and chain; 3A-3C; explainer readiness; freeze task; figures; exit gate.
**Optimization focus:** reuse Stage 2 graphs; cap ego-subgraphs at 256 recent edges; chain DAG via sorted indices; no dense subgraph matrices; batch inference; cache per-window graphs.
**Figures:** S3-F01-F12.
**Smoke:** P1/P2 small slice; prevalence audit before any chain claim.
**Exit gate:** quarantine, chain DAG, label-free chain attrs, window isolation, membership alignment, IG/GNNExplainer dry run, expandable head.

### 4.4 Stage 4

**Notebook:** `code/stage4-continual-protocol.ipynb`.
**Data:** Stages 1-3, UNSW, K=5; K=10 after review.
**Cell plan:** load/K10 scaler; scenario streams; budget masks; 30-trial P1 tuning; anchors; `xai_core` + 10-seed nulls; policy engine + anchor views; freeze protocol; figures; exit gate.
**Optimization focus:** CPU-side generation with pyarrow/numpy; parallelize only inside vectorized ops; checkpoint the 10 base null models; reuse P1 tuning trials; no P2-P5 reads outside the calibrated null (which is P1-only).
**Figures:** S4-F01-F11.
**Smoke:** K=5, one scenario, 1 seed; verify mask sums and anchor counts.
**Exit gate:** the 9 guide assertions, especially budget exactness, anchor train-disjointness, U1/U3/U4/U5 semantics, floor finiteness.

### 4.5 Stage 5

**Notebook:** `code/stage5-continual-learning.ipynb`.
**Data:** Stages 1-4, UNSW, K=5.
**Cell plan:** load + engines; P1 train/Fisher/Tier-1; period loop (test, budget, delay, head expansion/update, R matrix, checkpoint); metric aggregation; 3-variant pilot (Frozen vs Naive-FT vs one replay under U1/U2/U3); scale decision; full method/policy runs; figures; exit gate.
**Optimization focus:** neighbor sampling + `trim_to_layer` for Tier-1; AMP; fused AdamW; gradient accumulation; per-period checkpoints; replay memory accounting; cache policy graphs; no epoch waste on unchanged graphs.
**Figures:** S5-F01-F13.
**Smoke:** 3 methods x 2 policies x 1 seed on 5% P1; verify test-then-train hash and head expansion.
**Exit gate:** the 9 guide assertions, especially test-before-train, memory invariant, head-expansion invariance, Tier-1 completeness.

### 4.6 Stage 6

**Notebook:** `code/stage6-explanation-drift.ipynb`.
**Data:** Stages 1-5, UNSW, K=5; Tier-1 checkpoints.
**Cell plan:** load/assert; 6A reliability; IG/GE/occlusion extractors; 2x2 decomposition; structural drift; temporal attribution; label-free monitoring; aggregate; figures; exit gate.
**Optimization focus:** batch IG (32 steps search, 64 final), k-hop GNNExplainer, float16 attribution cache, 2x2 cache reuse, anchor subset for reliability, shard by scenario/policy across Kaggle sessions.
**Figures:** S6-F01-F12.
**Smoke:** one method/policy/scenario, 20 anchors, all explainers; check noise-floor parity and cache equivalence.
**Exit gate:** the 9 guide assertions, especially frozen weight drift, U1 policy drift, 2x2 cache equivalence, attribution finiteness/simplex, label-randomisation invariance.

### 4.7 Stage 7

**Notebook:** `code/stage7-drift-utility.ipynb`.
**Data:** Stages 1-6, UNSW, K=5; triggers from S5/S6.
**Cell plan:** load/assert; 7A signal tests; trigger matrix; only triggered C1-C4; label-budget benchmarks; update scheduling; ablations; replication later; paper-case synthesis; figures; exit gate.
**Optimization focus:** reuse Stage 5 runs/checkpoints; cache drift scores; only train untriggered-free variants; label-budget selection on CPU; exact query accounting; no retraining for observational analyses.
**Figures:** S7-F01-F11.
**Smoke:** trigger table only, then one triggered algorithm vs one baseline.
**Exit gate:** the 10 guide assertions, especially trigger fidelity, memory, C3 asymmetry, zero label leakage, exact budget parity, provenance.

---

## 5. Agent workflow

### 5.1 Roster

| Agent | When | Scope | Guardrails |
|---|---|---|---|
| Lead | throughout | plan, contracts, Kaggle credentials, integration, user gates | owns secrets; final say on artifacts |
| `code-stageN` | one fresh agent per stage, sequential | one notebook, smoke run, figures, optimization ledger | no edits to prior stages; no silent guide changes |
| `debug-stageN` | only after a failed run | reproduce from logs, smallest failing case, root cause, one fix | no feature work; two-fix limit; edits only after handoff |
| `review-stageN` | after every stage, before next stage | read-only leakage/splits/seeds/metrics/figures/exit gate | findings worst-first with cell:line; blocks next stage |
| `run-stageN` | optional | Kaggle push/poll/pull | only with an approved 0600 token file; otherwise lead |

Sequential stages, one notebook per editor, one Kaggle kernel at a time. Parallel work is limited to reading, review of completed artifacts, and replication after the protocol is frozen.

### 5.2 Code-agent brief template

```text
You are code-stageN for /home/isleopotato/Desktop/xai_proj.
Read AGENTS.md, project_plan_docs/implementation_plan_2026-12-01.md, the
stage guide, and prior-stage manifests. Write exactly one notebook at the
path in the plan. Do not edit prior stages, do not create sidecar source
files, do not change the leakage contract. Implement the cells in order.
Write the contract test first and confirm it fails for the missing
behavior, then fix and confirm green. Generate every figure in the stage
figure suite and the figure_manifest.csv. Run the 1-5% smoke, then stop
and report: notebook path, smoke command, gate output, figure list,
optimization_report.json, results row, deviations, open questions.
```

### 5.3 Review-agent brief template

```text
Read AGENTS.md, the plan, the stage guide, the notebook, the generated
manifests/results. Audit leakage, seeds, splits, metric code, figure
provenance, exit gate, and optimization ledger. Do not edit anything.
Return findings worst-first with file:cell:line, evidence, and severity.
Block the next stage if a high/medium finding is unresolved.
```

### 5.4 Debug-agent brief template

```text
Read AGENTS.md, the stage guide, the failing log, and the relevant
notebook cells. Reproduce the smallest failing case. Identify the root
cause from the traceback, not a guess. Propose one minimal fix, apply it
only after taking ownership from the code agent, rerun the failing case.
Stop after two failed fixes and report what was learned plus the next test.
```

### 5.5 Handoff

Each stage returns: notebook path, one run command, smoke table, exit-gate output, results CSV rows, figure manifest, optimization report, deviations, open questions. The lead appends 1-3 lines to `notes.md`, updates the artifact contract, and schedules the review.

### 5.6 Credentials and transport

The lead runs Kaggle push/poll/pull so the token never enters a subagent prompt. If a dedicated run agent is used, the token lives in a 0600 file and the agent is instructed never to print it. Stage artifacts are chained through private, versioned Kaggle datasets; uploading derived artifacts requires explicit user approval. No raw IP data is uploaded.

---

## 6. First sprint checklist (Stage 1, UNSW)

- [ ] Download only the UNSW raw CSV into `data/raw/`; verify size/schema.
- [ ] Add failing contract test for `l7_freq_map` key handling; confirm red.
- [ ] Fix at one boundary; confirm green.
- [ ] Set `RUN_DATASETS=["unsw_v3"]`, `K_LIST=[5]`, `SMOKE_FRAC=0.01`.
- [ ] Timestamp-aligned 80/20 split + model-identical train/val QA count.
- [ ] Generate S1-F01-F10 and `figure_manifest.csv`.
- [ ] Run 1% smoke; all gates and figures pass.
- [ ] Run full UNSW K=5 on Kaggle CPU; pull artifacts to `runs/stage1/`.
- [ ] Write results row, optimization report, manifest hashes.
- [ ] Review leakage + exit gate; freeze Stage 1 UNSW artifacts.
- [ ] Append 1-3 lines to `notes.md`.

## 7. Open decisions

1. Stage 1 validation boundary: timestamp-aligned split (recommended) or keep the count-based 80/20 split and document the residual.
2. Private Kaggle artifact datasets for stage chaining: approve when Stage 1 finishes.
3. Kaggle credentials for a run agent: lead-only or an approved 0600 token file.
4. Figure volume: the plan lists 10-13 per stage; trim if the paper target requires a smaller appendix.

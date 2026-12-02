# Leftovers and Deferred Work

Status: active. Every deferred item is recorded here; nothing is silently dropped.
Last updated: 2026-12-01.

| ID | Item | Status | Execute when | Effort | Blocks current work? |
|---|---|---|---|---|---|
| L1 | Full RQ1 grid: G1-G6 × F1/F2/F6 × N0-N3 × 5 seeds, T3/T5/T6/T7, tabular tuning, 12 figures | **PLANNED — will execute** | Before RQ1 results are treated as final; ideally before Stage 4 is frozen, otherwise rerun affected Stage 4/5 runs | 4-6 days calendar, 4-8 GPU hours | No immediate block, but a later run can change G*/L* and invalidate downstream results |
| L2 | T-Host max-vs-noisy-or control | **PLANNED — will execute** | Before Stage 3 results section or Stage 6; after Stage 4 if schedule requires | 0.5-1 day, focused Kaggle run | No; T-Flow is the frozen primary task |
| L3 | T-Subgraph native full-scale collapse (all-benign at 2-hop/full data) | **PLANNED — will execute** | Before Stage 3 results section or Stage 6 | 1 day, focused Kaggle run | No; T-Flow is frozen |
| L4 | Stage 1 residuals: public deterministic IP salt, in-memory sort, K10 figures, P1-train internal duplicate reporting, figure source tables | **BACKLOG — execute before release** | Before paper/release; K10 figures only if K=10 is reported | 1-2 days | No |
| L5 | Stage 2 tabular 30-trial tuning and per-mask RF/MLP cells | **PLANNED with L1** | Same checkpoint as L1 | Included in L1 | No |
| L6 | Stage 3 actual PyG GNNExplainer (current gate uses mask-optimisation readiness) | **CONDITIONAL** | Only if the paper needs PyG GNNExplainer specifically; mask-based readiness is already recorded | 0.5 day | No |
| L7 | G6, Subgraph-Chain, Experiment 3B, Experiment 3C hidden-first-stage | **GATED-OFF for UNSW — will not execute** | Revisit only for another dataset if its chain gate is CHAIN_RICH/CHAIN_SPARSE | — | No; full audit found zero attack-to-attack stepping stones (CHAIN_ABSENT) |
| L8 | Full Stage 2 six-graph result cannot be claimed until L1 completes | **DEPENDENCY** | Same as L1 | Included in L1 | RQ1 paper claims only |

## Execution order

1. **Continue Stage 4 now** using the frozen T-Flow/L2 recipe. Stage 4 is marked provisional with respect to L1: if L1 changes the Stage 2/3 freeze, rerun the affected Stage 4/5 cells.
2. Run **L2 and L3** as one focused Stage 3 revision after Stage 4 or before Stage 6. They do not change the T-Flow freeze.
3. Run **L1** before RQ1 results are finalized. It is the long pole: 360 GNN runs, ~180 T3/T5 controls, ~60 tabular/T4 runs.
4. Clear **L4** before paper/release.
5. **L7 is not a pending run**: it is a documented empirical limitation of UNSW for this proxy-chain definition. Do not claim chain experiments were run.

## Guardrails

- L1 must use the same P1 train/P1 val/P2 test quarantine and full/unique reporting as Stage 2/3.
- L2 must report both `max` and `noisy-or`; current full result has only noisy-or.
- L3 must use saved T-Flow embeddings/probabilities and a class-balanced or calibrated subgraph head; diagnose why the full 2-hop native head collapses.
- Until L1 completes, RQ1 claims must say "focused G1/G2/G4, F2, N0" and must not imply the full six-graph grid.

## Stage 4 calibration blocker

The 30-trial Period-1 search is complete. Best E-GraphSAGE P1 val Macro-F1 is 0.4542, below the guide's 0.50 sanity gate; E-GAT 0.2911, GINE 0.3494. The 10-seed noise floors are not run. Resolution options: accept an exploratory sub-0.50 calibration, change the frozen primary task/graph, or run the deferred full RQ1 grid to look for a stronger graph.

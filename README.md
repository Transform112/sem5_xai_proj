# sem5_xai_proj

Research code for **updating graph-based intrusion detectors under drift on NetFlow v3**. The study compares E-GraphSAGE / graph formulations with tabular ceilings, then tests actionable task formulations and attack chains under a chronological continual-learning protocol.

## Repository contents

| Path | Contents |
|---|---|
| [`project_plan_docs/`](project_plan_docs) | Study plan and the seven stage technical guides |
| [`code/`](code) | One notebook per completed/started stage |
| [`results/`](results) | One CSV row set per full or pilot run |
| [`notes.md`](notes.md) | Running research log, decisions, open issues, and superseding notes |
| [`AGENTS.md`](AGENTS.md) | Project working rules and reproducibility constraints |
| [`requirements.txt`](requirements.txt) | Python environment for laptop and Kaggle runs |

Raw datasets, virtual environments, model checkpoints, and large intermediate artifacts are intentionally excluded. Stage artifacts remain local under `artifacts/`; the notebooks document the exact paths and generation logic.

## Current status

- **Stage 1 — data foundation:** complete for `unsw_v3`, K=5 and K=10. N=2,350,609 after exact deduplication; 943,782 benign background flows; attack-anchored periods; 12 figures; 13/13 exit gate; 38/38 artifact hashes verified.
- **Stage 2 — graph suitability:** focused scale complete (G1/G2/G4, F2, N0, 5 seeds, 45 runs). Full six-graph grid was not run. Tabular XGBoost remained strongest; no GNN beat the causal T4 baseline, so the graph-gain claim is negative in this formulation.
- **Stage 3 — actionable tasks and chains:** pilot started, not complete. Full chain audit found **zero attack-to-attack stepping stones** at τ=30/120/600 s on P1/P2, so `CHAIN_ABSENT` gate applies and G6/chain-subgraph experiments are skipped. A 5% 3-seed pilot covers T-Flow hop depth, windowed T-Host, and T-Subgraph-Ego; provisional freeze is T-Flow, L=2, single-level. The Stage 3 exit gate is 6/9; GNNExplainer, expandable-head, and zero-label chain checks remain.

### Headline Stage 2 result

Full / unique-only P2 Macro-F1, 5 seeds:

| model | full | unique |
|---|---|---|
| XGB-F2 | 0.5767 | 0.5412 |
| XGB-T4 | 0.5183 | 0.4771 |
| E-GraphSAGE G2 endpoint | 0.4096 | 0.3415 |
| E-GraphSAGE G4 windowed | 0.3684 | 0.3006 |
| E-GraphSAGE G1 host | 0.2870 | 0.2441 |

### Headline Stage 3 pilot result

- Attack-to-attack stepping-stone edges: **0** at every tested τ.
- T-Flow G2: L1 0.4175 / L2 0.3938 / L3 0.3482 full Macro-F1; P1 validation selected L2.
- T-Host native 0.9833 vs flow-induced 0.7462.
- T-Subgraph-Ego native campaign recall 0.8828 vs flow-induced 1.0000.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order:

1. [`code/stage1-data-foundation-unsw-v3.ipynb`](code/stage1-data-foundation-unsw-v3.ipynb)
2. [`code/stage2-graph-suitability.ipynb`](code/stage2-graph-suitability.ipynb)
3. [`code/stage3-actionable-tasks.ipynb`](code/stage3-actionable-tasks.ipynb)

Stage 1 expects `data/NF-UNSW-NB15-v3.csv` and writes `artifacts/stage1/unsw_v3/`. Stage 2 consumes those artifacts. Stage 3 also consumes the provisional Stage 2 recipe at `artifacts/stage2/unsw_v3/frozen_stage2_recipe.json`.

Kaggle kernels used for the large runs are recorded in the research log and linked below:

- Stage 1: <https://www.kaggle.com/code/mysteriousavailable/stage-1-data-foundation-unsw-v3>
- Stage 2: <https://www.kaggle.com/code/mysteriousavailable/stage-2-graph-suitability-focused>

## Reproducibility rules

- Exact deduplication before splitting.
- Fixed seeds and chronological splits.
- Preprocessing fitted only on Period-1 train.
- Periods 3–5 quarantined from Stages 2–3.
- Full and duplicate-free (unique-only) metrics reported side by side where relevant.
- Background period excluded from continual-learning periods.

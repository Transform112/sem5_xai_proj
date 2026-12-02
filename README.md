# sem5_xai_proj

Research code for **updating graph-based intrusion detectors under drift on NetFlow v3**. The study compares E-GraphSAGE / graph formulations with tabular ceilings, then tests actionable task formulations and attack chains under a chronological continual-learning protocol.

## Repository contents

| Path | Contents |
|---|---|
| [`project_plan_docs/`](project_plan_docs) | Study plan and the seven stage technical guides |
| [`code/`](code) | One notebook per completed/started stage |
| [`results/`](results) | One CSV row set per full or pilot run |
| [`notes.md`](notes.md) | Running research log, decisions, open issues, and superseding notes |
| [`LEFTOVERS.md`](LEFTOVERS.md) | Deferred work, gated-off items, execution triggers, and dependencies |
| [`AGENTS.md`](AGENTS.md) | Project working rules and reproducibility constraints |
| [`requirements.txt`](requirements.txt) | Python environment for laptop and Kaggle runs |

Raw datasets, virtual environments, model checkpoints, and large intermediate artifacts are intentionally excluded. Stage artifacts remain local under `artifacts/`; the notebooks document the exact paths and generation logic.

## Current status

- **Stage 1 — data foundation:** complete for `unsw_v3`, K=5 and K=10. N=2,350,609 after exact deduplication; 943,782 benign background flows; attack-anchored periods; 12 figures; 13/13 exit gate; 38/38 artifact hashes verified.
- **Stage 2 — graph suitability:** focused scale complete (G1/G2/G4, F2, N0, 5 seeds, 45 runs). Full six-graph grid was not run. Tabular XGBoost remained strongest; no GNN beat the causal T4 baseline, so the graph-gain claim is negative in this formulation.
- **Stage 3 — actionable tasks and chains:** complete for `unsw_v3` at full P1/P2 with 5 seeds and all 8 exit-gate checks. The full chain audit finds **zero attack-to-attack stepping stones** at τ=30/120/600 s, so `CHAIN_ABSENT` applies and G6/chain-subgraph experiments are skipped. Frozen task: T-Flow, L=2, single-level flow deployment. T-Subgraph native collapsed to all-benign on full data; the flow-induced subgraph control is stronger. T-Host native beats the noisy-or flow-induced host control.
- **Stage 4 — protocol and calibration:** protocol core and the 30-trial Period-1 backbone search are complete. Best E-GraphSAGE P1 validation Macro-F1 is **0.4542**, below the guide’s 0.50 model-sanity gate; E-GAT 0.2911 and GINE 0.3494. The 10-seed noise floors are therefore not run and Stage 4 is **blocked**, not complete. This is a model-ceiling finding on the frozen G2/F2/N0 T-Flow setup.

### Headline Stage 2 result

Full / unique-only P2 Macro-F1, 5 seeds:

| model | full | unique |
|---|---|---|
| XGB-F2 | 0.5767 | 0.5412 |
| XGB-T4 | 0.5183 | 0.4771 |
| E-GraphSAGE G2 endpoint | 0.4096 | 0.3415 |
| E-GraphSAGE G4 windowed | 0.3684 | 0.3006 |
| E-GraphSAGE G1 host | 0.2870 | 0.2441 |

### Headline Stage 3 full result

- Attack-to-attack stepping-stone edges: **0** at every tested τ; chain gate `CHAIN_ABSENT`.
- T-Flow G2 full Macro-F1: L1 0.4135, L2 0.4014, L3 0.3972. P1 validation selected L2, but L1 is stronger on P2.
- T-Host native 0.9004 vs noisy-or flow-induced 0.3408 on 716 source-host/window units.
- T-Subgraph-Ego native 0.4139 with campaign recall 0.0 (all-benign collapse); flow-induced subgraph 0.9530 with campaign recall 1.0.
- Full 5-seed results: [`results/stage3_full.csv`](results/stage3_full.csv); freeze and exit gate in `artifacts/stage3/unsw_v3/` locally.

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

Stage 1 expects `data/NF-UNSW-NB15-v3.csv` and writes `artifacts/stage1/unsw_v3/`. Stage 2 consumes those artifacts and writes `artifacts/stage2/unsw_v3/frozen_stage2_recipe.json`. Stage 3 consumes the P1/P2 artifacts and that Stage 2 recipe; the full run writes `artifacts/stage3/unsw_v3/`. Large artifacts are intentionally not committed.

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

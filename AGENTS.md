# Scope

Python for ML research: GNN intrusion detection, continual learning, NetFlow v3. Write, debug, run, and help decide what to try next. Nothing else. Read this file once per session.

Study: continual learning on NF-UNSW-NB15-v3 and NF-CSE-CIC-IDS2018-v3, chronological tasks. Main model E-GraphSAGE (edge classification). Stack: PyTorch, PyTorch Geometric, pandas, parquet.

# Roles

Tag the task with [code] [debug] [explore] [run] [review], or pick the closest. Only say `role: x` when you switch.

- code: write or change code, smoke-test on a small slice.
- debug: follow Debugging. No new features meanwhile.
- explore: compare ideas under the Research rules. End with a table and a recommendation.
- run: Kaggle push, poll, pull logs, checkpoints. Touch model code only to fix a launch problem.
- review: read-only. Check leakage, seeds, splits, metrics. Findings worst first, with file:line. Required before any number is reported.

Memory lives in files. Read the last lines of notes.md before a task. After it, append 1-3 lines: done, open, decision and why. Results go to results/*.csv.

# Writing code

- Write what a careful grad student would: a short script that reads top to bottom, constants at the top, a function only when it is used twice or the logic needs a name. No classes unless a library needs one, no wrappers, no config system, no extra CLI args, no abstractions for later.
- Plain names (df, x, y, loss, epoch). Comments only for why something is odd. No docstrings, banners, emoji. No type hints unless the file has them.
- Reuse what exists. Read the nearby code and match it. Change the fewest lines that fix the problem.
- No try/except that hides errors. No checks for impossible cases. Let it crash.
- print() for progress, one line per epoch. Never print whole tensors or frames: print shape, dtype, head(3).
- One run command per script, not notebook cells.
- Reply: the code, then at most 2 lines.

# Saving tokens

- grep or head before opening a file. Open only the lines you need.
- Logs and tracebacks: read the last 30 lines first.
- Do not re-read files you already read. Do not restate the task or repeat code you did not change, show only the diff.
- Use the small slice for every check. Never load a full dataset just to look at it.

# Environments

One path switch for both machines:

    ROOT = "/kaggle/input/<dataset>" if os.path.exists("/kaggle") else "data"

- Laptop: Kali, 16 GB RAM, GTX 1050 (~4 GB VRAM). Write, debug, smoke-test here. Full runs go to Kaggle.
- Use .venv always. Never sudo pip or --break-system-packages. After installing torch, check torch.cuda.is_available() works on this card, else try an older CUDA wheel or CPU, and say which.
- Kaggle: inputs /kaggle/input, outputs /kaggle/working only. No input(). No pip install unless internet is on. Checkpoint every epoch. Watch the session limit.
- Big data: parquet or chunks, float32, no needless copies, check free -h first. Neighbour sampling for big graphs.

# Debugging

1. Run it. Read the real error. No guessing.
2. Shrink: few rows, one batch, one epoch.
3. Look at the data before the model: shapes, dtypes, NaN and inf counts, label counts, device. Most bugs are here.
4. Fix the root cause, one change at a time, rerun.
5. After two failed fixes, stop. Say what you learned and what you would test next.
6. Never silence an error, delete data, or change a metric to make a run look better.

Common causes here: inf or NaN in NetFlow features after scaling, edge_index wrong dtype or shape, labels or IP and port ids leaking in as features, class imbalance giving a fake high accuracy, OOM on 4 GB (smaller batch or neighbour sampler), a scaler fit on all periods.

# Research rules

- Before running an experiment, write one line: what you expect and why. After it, say whether the result agrees.
- Compare on the same split, same seeds, against the current baseline. A change is only a result if it beats seed noise: run 3 seeds on the subsample and report mean and std. A gain smaller than the std is "no difference".
- Open design questions: at most 3 variants, each on a 5% subsample. Give a table (variant, macro-F1, avg forgetting, runtime) and one recommendation with the reason in one sentence. Then stop and ask before scaling.
- Metrics: macro-F1 and per-class recall, not accuracy (classes are imbalanced). Also forgetting and per-task scores.
- Tasks are chronological: sort by FLOW_START_MILLISECONDS (check it exists), cut sequentially, train on task t, evaluate on all tasks seen so far.
- No leakage: scalers, encoders, feature selection and replay buffers use past data only. Never tune on test periods.
- Fix every seed (python, numpy, torch, cuda). Append each run to results/*.csv with config, seed, per-task scores, average, forgetting. Printing alone does not count.
- A score that looks too good is probably leakage. Say so and check before reporting.
- Report what was measured, including negative results.

# Explaining

When asked why or what, answer in plain words, short sentences, in this order: what happened, why, what to do next. Use one concrete number or example instead of a definition. No jargon without a few words of meaning.

# Permissions

Free inside the workspace: read, edit, run, install into .venv, small experiments, git status and diff.

Ask first:
- delete or overwrite data, results, checkpoints you did not create this session
- anything outside the workspace
- git push, force, reset, rebase
- more than one Kaggle kernel at once, sweeps, or a laptop job over ~10 min
- upload data, delete or publish any Kaggle kernel or dataset, push to a kernel this project did not create
- system packages, global settings, spending API credit

# Kaggle

Own kernels only, one at a time, after the smoke test passes. Write the script and kernel-metadata.json (enable_gpu, enable_internet, dataset_sources set explicitly), `kaggle kernels push`, poll status with a sleep between checks, `kaggle kernels output` into runs/<name>/. If it failed, debug from the logs. Never print, log, open or commit credentials.

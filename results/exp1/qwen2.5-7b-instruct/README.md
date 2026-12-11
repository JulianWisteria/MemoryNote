# NoteClarity · Qwen2.5-7B-Instruct on ALFWorld

One scored episode per condition on **the same 134 held-out games** (`eval_out_of_distribution`): 938 episodes across six task families. The unit for comparing two conditions is **a game**, not two independent runs. This release contains 7B only.

| Note style | Correct note | Wrong note | Correct minus wrong |
|---|---:|---:|---:|
| No note (baseline) | 101/134 (75.4%) | — | — |
| Ambiguous | 94/134 (70.1%) | 90/134 (67.2%) | +4 wins |
| Operational | 107/134 (79.9%) | 63/134 (47.0%) | +44 wins |
| Over-specific | 104/134 (77.6%) | 61/134 (45.5%) | +43 wins |

The no-note row is a single reference, not a correctness condition. For operational notes, switching from correct to wrong turned **48 wins into failures and 4 failures into wins**. Operational-correct versus no-note instead gained 14 games and lost 8 (net +6). For the heat-then-place family, no-note, operational-correct and operational-wrong won 21, 19 and 1 of 23 respectively. These are observed outcomes; they do not on their own identify which actions caused a failure.

## What to open

| File | Unit / interpretation |
|---|---|
| `paired_tasks.csv` | One row per game: ID, game name, family and seven binary outcomes (`1` = won). Use for task-level or matched analysis. |
| `condition_summary.csv` | Seven conditions. `steps`, `invalid_actions` and `parse_errors` are **totals**; `mean_steps` is per episode. Rates are fractions in [0,1]. |
| `family_summary.csv` | 42 rows (seven conditions × six families); use the family-specific `n` as denominator. |
| `paired_flips.csv` | All 21 distinct condition pairs. `gain` means reference failed, comparison won; `loss` is the reverse. Net wins = gain − loss. |
| `summaries/*.json` | Seven original condition summaries, copied byte-for-byte from the run archive. Includes termination counts and the configuration of both workers. |
| `audit.json` | Checksums for the original archive and zipapp, base revision, frozen harness fingerprint, coverage, and prompt-injection checks. |
| `verify_export.py` | Offline audit and export from the original archive; Python 3.10+ standard library only. |
| `noteclear_formal_v1.pyz` | Exact executable used in the run, including Python source, configuration, prompts, attribution, six note files, and tests. Read as a ZIP to inspect it without executing. |
| `formal-runner.patch` | Optional reviewable Git patch for the harness against upstream `ec7416174a0052cde9afb7df5d68a5907f916fb5`. Not required for verification. |

## Recompute without a GPU

From this results directory, put a private copy of `noteclear-7b-results.tar.gz` **next to** `verify_export.py` (or pass its path) and run:

```bash
python verify_export.py noteclear-7b-results.tar.gz --runner noteclear_formal_v1.pyz --out rebuilt-7b
```

Use a fresh output directory. Compare the four CSVs, `audit.json` and `summaries/` against the checked-in files. The original archive SHA-256 is `51e3f3376dbdf9a1c26c85aea59ea0ef8936143df54d944c499c0473ccc2ec0e`; the exact runner SHA-256 is `5be49186710c7fbfa8f832fc22b35de756c6c0a7401d2708a81736e7cdf73038`. The separate `release.bundle` hash fingerprints the contents of the harness, not the zip file.

The verifier checks identical manifests (game name **and** family), both 67-game shards, 938 scored histories, scores versus reward and termination reason, and the reported condition/family totals. For **all 804 note episodes**, it compares the initial prompt byte-for-byte as text against the same game's baseline prompt plus the expected family note. This verifies injection, **not** that the agent followed the note. No infrastructure-error records were found in the supplied archive.

## Re-run inference (optional; not needed to verify the results)

The 7B launcher is written for the original two-GPU Linux layout: Python 3.12.3, two RTX 4090s, one vLLM endpoint/GPU (ports 8000/8001), two contiguous shards per condition. Serving environment: `/root/memorynotes-env` with `vllm==0.8.5.post1`, `torch==2.6.0+cu124`, `transformers==4.51.3`. Evaluation environment: `/root/alfworld-env` with `alfworld==0.4.2`, `textworld[pddl]==1.7.0` and an OpenAI-compatible client. ALFWorld text data including `logic/` must be in `/root/shared-nvme/alfworld-data/`; 7B weights must be in `/root/shared-nvme/models/Qwen2.5-7B-Instruct/`.

On that prepared host, from the directory containing the zipapp:

```bash
/root/alfworld-env/bin/python -u noteclear_formal_v1.pyz --matrix
```

Default without `--matrix`: baseline only. Existing valid records in `/root/shared-nvme/memorynote-runs/formal-7b-v1/` are resumed, **not rerun**. For a fresh replication use an isolated workspace/volume with no previous output at this path; do not delete the original data. One-shot ReAct, temperature 0, request seed 0, 512 output tokens per request, maximum 30 steps per game. A win is ALFWorld's `won` signal, **not** `done`; a 30-step timeout is not a win. Changing the serving environment can change individual trajectories even with the same seed.

## Handoff and interpretation

- Extract the outer handoff ZIP outside the repository and copy just `results/qwen2.5-7b-instruct/` into your review branch. Keep the original raw archive separately for the team (it includes trajectory and service logs); it is not in this public-facing directory. Do not add model weights, `.env`, caches, or the private raw archive to the commit. The historical upstream `runs/full_summary.json` (103/134) is not this formal baseline and is left untouched.
- To review source changes on the pinned upstream commit, from the repository root: `git apply --check results/qwen2.5-7b-instruct/formal-runner.patch`. Apply separately only if you want to adopt the harness edits. On a newer branch, review differences first. The zipapp is sufficient even if the patch is never applied.
- Correct versus wrong differed much more for operational and over-specific wording than for ambiguous wording. This is descriptive evidence for **these frozen notes**. Wording, information content, length and procedural detail vary together; no independent clarity effect, action-level note-following rate, statistical significance, or 14B result is claimed here.

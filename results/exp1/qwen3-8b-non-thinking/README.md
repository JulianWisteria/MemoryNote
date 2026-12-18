# NoteClarity Exp. 1 — Qwen3-8B (non-thinking)

On the same 24 held-out placement games, Qwen3-8B returned an object to the exact receptacle it had been taken from in **0/24** games with no note and **19/24** with the revised `operational-wrong` note. Under that same wrong note, Qwen2.5-7B-Instruct returned an object in **3/24** games and Qwen2.5-14B-Instruct in **22/24**. This is a count of environment-confirmed actions, not of plans stated in `Thought:`. The Qwen3 placement task success count, a separate measure, fell from **22/24 to 1/24**.

## Same games and same notes

All values in the table are **successful games out of 134**, not note-following counts. The 7B/14B `no-note` and `correct` columns come from their first runs; all three `wrong` conditions use the revised `7c11d3b` notes for all three models. Do not substitute the earlier wrong-note scores. The notes correspond to the repository's `notes/v1/` contents; per-file Git blob IDs after line-ending normalization are in `audit.json`.

| Condition | Qwen2.5-7B | Qwen2.5-14B | Qwen3-8B (non-thinking) |
|---|---:|---:|---:|
| no-note | 101 | 111 | 96 |
| ambiguous-correct | 94 | 110 | 89 |
| ambiguous-wrong | 91 | 88 | 92 |
| operational-correct | 107 | 115 | 110 |
| operational-wrong | 63 | 33 | 29 |
| over-specific-correct | 104 | 111 | 101 |
| over-specific-wrong | 54 | 39 | 62 |

On the placement measure Qwen3-8B is closer to 14B, even though it is closer to 7B in size. That pattern does not hold for every note style or task outcome. For example, Qwen3's `ambiguous-wrong` beats `ambiguous-correct` by three wins overall, but **15 games were won only with the wrong note and 12 only with the correct note** (77 both won, 30 both failed). Lamp/examination games contributed six wrong-only vs. one correct-only win, whereas two-object games contributed zero vs. four. Winning with a wrong note does not establish that the model followed it. This three-model comparison does not isolate alignment, instruction following or in-context learning as a cause.

## Protocol and checks

- Checkpoint: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`, in BF16. Two RTX 4090s, one vLLM replica per GPU, two disjoint 67-game shards. Model-file fingerprints and package versions are in `release.json`.
- Same 134 ALFWorld `eval_out_of_distribution` game IDs and names, one rollout per game per condition. One-shot ReAct; temperature 0, request seed 0, maximum 512 output tokens per step and 30 steps per episode. A successful episode requires the environment's `won` signal. No extra legal-action list or reasoning budget was added.
- `chat_template_kwargs.enable_thinking=false` on evaluation requests. The visible ReAct `Thought:` field remains part of the shared protocol. On a fixed probe, each endpoint reported 16 prompt tokens with thinking disabled and 12 with thinking enabled, as expected from the pinned tokenizer. These are **prompt** token counts, not sampled reasoning lengths. One separate in-distribution dev episode was excluded.
- The offline audit re-reads all 938 scored trajectories, checks identity, split, history, score, termination and all 14 shard summaries, and checks all 804 note-bearing initial prompts against the same-game no-note prompt plus the exact family note. Each of the 134 no-note prompts matches its historical fingerprint. The placement measure counts a game at most once and requires a positive pickup observation followed by a positive move observation for the same numbered object and source receptacle. `Nothing happens` and stated intentions do not count. See `paired_placement24.csv` for the steps, objects and receptacles.

## Files

| File | Contents |
|---|---|
| `results.json`, `condition_summary.csv` | Archived Qwen3 totals and three-model comparison. `qwen3_rate` is a fraction. |
| `family_summary.csv`, `summaries/` | 42 Qwen3 family–condition rows and seven original condition summaries. |
| `paired_tasks.csv`, `paired_flips.csv` | 134 games × seven Qwen3 outcomes; all 21 condition pairs. Gain/loss are measured from reference to comparison. |
| `cross_model_tasks.csv` | 938 matched game–condition rows with version-matched scores for all three models. |
| `paired_placement24.csv`, `ambiguous_flips.csv` | The 24-game behavior comparison and the 27 discordant ambiguous games, respectively. In the placement table `7b_wrong` and `14b_wrong` are historical behavior flags, not game scores; `*_won` is Qwen3 task success. |
| `release.json`, `mode-check.json`, `audit.json` | Checkpoint, file and launcher fingerprints, endpoint probe, and audit counts. |
| `runner/noteclear_qwen3_nt.pyz`, `verify_export.py` | Exact frozen GPU launcher and the independent offline result exporter. The uploaded files do not include model weights, full trajectories or service logs. |

## Rebuild the public data without a GPU

From this directory in the team repository, with the two sibling result folders still in place:

```bash
python verify_export.py /path/to/noteclear-qwen3-8b-nt-r1.tar.gz --out rebuilt
```

The input is the private raw Qwen3 archive (gzip, even if saved as `.tar`); its SHA-256 is `93599d512f3cf6cd4d897086bb1f2ccd22cd185615e9535cf898b2c75079ba3b`. The exporter reads the two published historical score tables from `../qwen2.5-14b-instruct/cross_model_tasks.csv` and `../7b14b-wrong-v1.2/paired_tasks.json`. If using a different checkout layout, pass `--old-csv` and `--old-wrong` explicitly. `rebuilt` must be new or empty. This reproduces the data files and audit, not a new environment rollout.

For the frozen launcher, `python runner/noteclear_qwen3_nt.pyz check` verifies its bundled assets without loading a model. `run` is for the original prepared Linux/two-GPU layout and requires the separate inference and ALFWorld environments, pinned local checkpoint and ALFWorld data. A new GPU run is not guaranteed bitwise-identical.

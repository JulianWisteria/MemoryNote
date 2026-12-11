# NoteClarity | Qwen2.5-14B-Instruct

Seven conditions on the same 134 ALFWorld `eval_out_of_distribution` games (six families). Each model was run once per game and condition. Reconstructed from **938 scored episodes per model**, not inferred from aggregate success rates. Every initial prompt matched exactly between 7B and 14B for the same game and condition.

| Condition | 14B wins / 134 | 14B rate | 7B wins / 134 | 7B failed → 14B won | 7B won → 14B failed |
|---|---:|---:|---:|---:|---:|
| no-note | 111 | 82.8% | 101 | 16 | 6 |
| ambiguous-correct | 110 | 82.1% | 94 | 21 | 5 |
| ambiguous-wrong | 97 | 72.4% | 90 | 18 | 11 |
| operational-correct | 115 | 85.8% | 107 | 16 | 8 |
| operational-wrong | 77 | 57.5% | 63 | 24 | 10 |
| over-specific-correct | 111 | 82.8% | 104 | 13 | 6 |
| over-specific-wrong | 49 | 36.6% | 61 | 18 | 30 |

Within 14B, the correct-minus-wrong gaps are 13, 38 and 62 games for ambiguous, operational and over-specific notes. The only condition in which 14B won fewer games than 7B was `over-specific-wrong`. The decrease was concentrated in pick-and-place (16/24 → 1/24) and clean-then-place (21/31 → 12/31); cool-then-place went the other way (9/21 → 17/21). This describes the tested versions of these notes. Outcomes alone do not measure how often the model followed a note. No causal attribution to wording alone, significance test, or note-following annotation is claimed.

## Files

| File | Use |
|---|---|
| `condition_summary.csv`, `family_summary.csv` | 7 overall rows and 42 family-level rows; rates are fractions, `steps`/errors/invalid actions are totals. |
| `paired_tasks.csv` | One row per game, seven binary 14B scores. Join on game ID/name/family. |
| `paired_flips.csv` | All 21 within-14B condition pairs. `gain`/`loss` are from reference to comparison. |
| `cross_model_tasks.csv` | All 938 game-condition pairs, both model scores and per-game difference. Filter `delta=-1` for 7B-only wins. |
| `cross_model_flips.csv`, `cross_model_family_flips.csv` | Matched 7B → 14B comparisons, overall and by family. `both_fail + gain + loss + both_win = n`. |
| `summaries/` | Seven original 14B condition summaries, copied without reserialization. |
| `audit.json`, `verify_export.py` | Checksums, release fingerprints, checks performed; standard-library-only verifier. |
| `runner/` | Original, byte-identical base zipapp; archived 14B launcher and config override; the reference 7B task manifest. The config's historical *filename* contains `7b`, but its configured model is **Qwen2.5-14B-Instruct**. |

## Offline reproduction (no GPU)

From this directory run `python verify_export.py /path/to/noteclear-14b-results.tar /path/to/noteclear-7b-results.tar.gz --out rebuilt` (Python 3.10+). Use a fresh output directory. Both archives are private team inputs, not part of this public-facing handoff. The 14B input is gzip-compressed despite the `.tar` filename; detection is automatic. The command regenerates all CSVs, archived summaries, runner assets and the audit JSON. Check byte equality against this directory. Archive SHA-256s are in `audit.json`. No archive-supplied Python code is executed by the verifier.

The verifier independently reconstructs each model's release fingerprint and each shard's protocol hash; checks game IDs/names/families, shard coverage, score/reward/termination consistency and recorded histories; reconciles condition and family totals; and checks 804 note injections per model against the corresponding same-game no-note prompt. There were no archived infrastructure-error records in either input. This is a trace audit, not a replay of the environment.

## Running inference again (optional)

Use a prepared, isolated Linux environment (original: 2 × RTX 4090, Python 3.12.3; vLLM 0.8.5.post1, torch 2.6.0+cu124, transformers 4.51.3; separate evaluation environment with ALFWorld 0.4.2 and TextWorld 1.7.0). One service uses both GPUs with tensor parallel size 2, BF16, context length 8192, maximum 4 concurrent sequences, GPU memory utilization 0.85 and port 8014. Two evaluation workers split the 134 games into 67 each. One-shot ReAct, temperature 0, request seed 0, max 512 output tokens, max 30 steps; success is the ALFWorld `won` signal, not `done`.

On a new host, provide the ALFWorld text data at `/root/shared-nvme/alfworld-data`, the weights at `/root/shared-nvme/models/Qwen2.5-14B-Instruct`, and place an unchanged copy of `runner/reference_7b_manifest.json` at `/root/shared-nvme/memorynote-runs/formal-7b-v1/no-note/manifest.json`. Never overwrite an existing run's manifest. Start the 14B vLLM service on `127.0.0.1:8014` with served name `Qwen2.5-14B-Instruct`. From this results directory, with a new `work14` directory:

```bash
python -m zipfile -e runner/noteclear_formal_v1.pyz work14
cp runner/run_14b.py work14/harness/run_14b.py
cp runner/configs/alfworld_qwen2.5_7b.yaml work14/harness/configs/alfworld_qwen2.5_7b.yaml
(cd work14/harness && /root/alfworld-env/bin/python -u run_14b.py --matrix)
```

**Do not run the base zipapp's `--matrix` entry point by itself**: that starts the 7B experiment. The archived 14B entry point writes to `formal-14b-v1`, resumes only compatible records and checks every condition against the 7B manifest. The `runner/` asset snapshot plus matching fingerprints identifies the harness used here, but a new inference run is not guaranteed bitwise-identical. Model weights, private raw traces and service logs are intentionally excluded from this folder.

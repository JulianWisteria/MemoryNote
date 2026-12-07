# NoteClarity: revised wrong-note experiments

Notes revision: `7c11d3b76cd0c52d4b12dd38aab1e3aa5e1fd1c4`. Only the three wrong-note conditions changed. This directory contains the new measurements, not replacements for the original 7B/14B result directories. No-note and correct-note conditions were **not rerun**. Both models used the same 134 held-out ALFWorld games; 3 conditions × 2 models × 134 = 804 new episodes.

| Condition | 7B v1 wins | 7B v2 wins | 14B v1 wins | 14B v2 wins |
|---|---:|---:|---:|---:|
| ambiguous-wrong | 90 | 91 | 97 | 88 |
| operational-wrong | 63 | 63 | 77 | 33 |
| over-specific-wrong | 61 | 54 | 49 | 39 |

Each cell is wins out of 134. V1 numbers are from the separate original model releases. Equal totals do not imply the same tasks succeeded. Note adherence has not been annotated.

- `results.json`: totals from the v2 run; `summaries/`: six original condition summaries, organized by model.
- `paired_tasks.json`: 134 task IDs, names and families, each with six v2 outcomes (1 = win).
- `release.json` records frozen inputs and exact digests. `noteclear_wrong_v2.pyz` is the launcher used, including the revised notes and original task manifest.
- Offline reproduction: `python export_results.py /path/to/noteclear-wrong-v2-7b-14b.tar.gz rebuilt` (Python 3.10+, standard library). It verifies the original compressed archive digest, note injection, task identities and recorded scores before exporting. The original archive, trajectories and logs are kept privately, not included here.

Original gzip archive SHA-256: `39b47e32f2d28645214b86f2fc1a85d430db2d66d1a9456771ebf69e5cfb318a`.

# Replication package: PII masking and label-free recall monitoring in document RAG

This repository holds the study code, the run records and the result tables of two complete runs of the study, the
offline follow-up analysis (Study 5), and a script that recomputes every result table from the stored records.
All personal data in the synthetic corpus is fabricated. No real organisation or person appears in it.

## Check the numbers
```
python3 reproduce.py             # both runs, a few seconds each; Python 3.10+ standard library only
python3 reproduce.py --study5    # also re-runs Study 5 (several minutes)
```
`reproduce.py` re-runs the analysis on the stored run records in a temporary folder and compares each recomputed
table with the stored one: CSV tables byte for byte, and `hypotheses.json`, which holds unrounded numbers, to 9
significant digits (its last digits depend on the machine's maths library). It downloads nothing and calls no model. The last line reads
`REPRODUCE OK` when everything matches. `SHA256SUMS` lists the checksum of every file (`shasum -a 256 -c SHA256SUMS`).

## Layout
| Path | Contents |
|---|---|
| `run4/` | the primary run: `paper/` (study code as it ran), `config/` (models, prices, plan, data pins), `runs/` (records), `results/` (tables) |
| `run5/` | the second run on a newly generated corpus, with the typed-placeholder policy (P3, configuration CP3) and the question-side answer gate (C1q); same layout |
| `study5/` | `study5.py` and its outputs under the pre-registered truth definition (`out_locked/`) and the any-detector definition (`out_any/`); it reads the stored records of `run4/` only |
| `analysis/make_figures.py` | draws the three data figures from the tables (needs matplotlib) |
| `rh/` inside each run | two small helper modules the study code imports; the orchestration layer that scheduled the stages is not part of this package |

### Run records (`runN/runs/`)
| File | Contents |
|---|---|
| `tg_plan.json.gz` | the generated plan: businesses, people, documents, planted values, questions, gold strings |
| `full/s02_prose.jsonl` | every prose-generation call: reply, token counts, cost |
| `full/s07_answers.jsonl` | every answer call: configuration, question id, reply, token counts, cost |
| `full/tg/prompts.json.gz` | the exact prompts sent for the answers |
| `full/tg/truth.json.gz`, `distractors.json.gz`, `units.json.gz` | exact truth labels, non-personal distractors, image units |
| `full/tg/ingest.json.gz` | per page: text, detector spans, merged spans, masked text, manifest |
| `full/tg/chunks.json.gz`, `retrieved.json.gz`, `gold_chunks.json.gz` | chunks, top-6 retrievals, gold chunks |
| `full/tg/gate.json.gz`, `shadow.json.gz` | chunk-gate and answer-gate detections; shadow capture on served chunks |
| `full/tg/answers_scored.json.gz`, `vault.json.gz` | scored answers; pseudonym vault (used for scoring only) |
| `full/tg/estimates.json.gz`, `tab_estimates.json.gz`, `tab_spans.json.gz` | recall estimates per window; the same on the public court-text benchmark |
| `full/tg/vrdu_*.json.gz` | scores on the public scanned-form set (ids and flags only; no document text) |
| `full/tg/loop.json.gz`, `release.json.gz`, `residual.json.gz` | feedback round, release checks, served-chunk residuals |
| `ledger.jsonl`, `spend.json`, `pins.lock.json` | per-call cost ledger, total spend, dataset pins |

### Where each table and figure of the paper comes from
| Paper item | Files |
|---|---|
| Leak rates and tests (Table 3, Fig. A1) | `run4/results/t04_leakage.csv`, `t04b_leak_tests.csv` |
| Answer quality (Section 5.3, Fig. A1) | `run4/results/t06_utility.csv`, `t06b_utility_tests.csv` |
| Pseudonyms against typed placeholders (Table 4) | `run5/results/t06_utility.csv`, `t06b_utility_tests.csv`, `t04_leakage.csv`, `t12_resolvable.csv`, `t12b_resolvable_tests.csv` |
| Question-side answer gate (C1q) | `run5/results/t04_leakage.csv`, `t04b_leak_tests.csv`, `t06_utility.csv` |
| Detection, masking coverage, release checks (Section 5.2) | `run4/results/t02_detection.csv`, `t02b_ensemble.csv`, `t02c_masking_coverage.csv`, `t09_release.csv`, `t05_residual_chunks.csv` |
| Monitor on the healthy pipeline (Tables 5 and A1) | `run4/results/t07_estimators_by_window.csv`, `t07b_estimators_summary.csv`, `t07c_estimability.csv` |
| Monitor under degradation (Table 6, Fig. 2) | `study5/out_locked/s5a_summary.csv`, `s5a_tracking.csv`, `s5a_windows.csv`; any-detector truth in `study5/out_any/` |
| Court text and small audits (Table A3) | `study5/out_locked/s5d_tab_calibration.csv` |
| Item definition, weighted recall | `study5/out_locked/s5e_itemdef_exclusion.csv`, `s5e_weighted_recall.csv` |
| All-occurrence answer gate on run 4 | `study5/out_locked/s5c_answer_gate.csv` |
| Planted items (Table A2) | `run4/results/t01_corpus.csv`, `items.csv` |
| Image path (Fig. A2) | `run4/results/t03_image_path.csv` |
| Feedback round | `run4/results/t08_loop.csv` |
| Scanned forms (Table A5) | `run4/results/t11_vrdu.csv`, `t11b_vrdu_estimators.csv`, `t11c_vrdu_pages.csv`, `vrdu_items.csv` |
| Run 4 against run 5 (Table A4) | the same tables under `run4/results/` and `run5/results/` |
| Hypothesis outcomes | `runN/results/hypotheses.json` |
| Cost | `runN/results/t10_cost.csv`, `runN/runs/spend.json`, `runN/runs/ledger.jsonl` |

## Re-running the study itself
`runN/paper/` is the study code as it ran. The stage functions are listed at the end of `paper/__init__.py`; they were
scheduled by an orchestration layer that is not included, so a full re-run needs a small driver that calls them in
order. Package versions are pinned in `paper/requirements-study.txt`; model ids and prices are in `config/`.
The generator and the detectors are named in `config/models.yaml` and `paper/backend.py`. The ledgers count 10,658 model calls for run 4
and 11,840 for run 5, pilot and canary stages included; each run took 13 to 14 hours on one 8-vCPU machine without a GPU.

## Data sources and licences
- Text Anonymization Benchmark (TAB), ECHR test split: MIT License, Norsk Regnesentral. A five-document subset is in
  `paper/fixtures/`; the full split is fetched at the pinned checksum in `config/data_pins.json`.
- VRDU Registration Forms: public filings released by Google Research for document-understanding research. No filing
  and no text from a filing is redistributed here; the records hold document ids and per-field flags only. The small
  test fixture of four filings used by the unit tests is left out.
- Fonts in `paper/fixtures/`: see `paper/fixtures/LICENSES.txt`.

## Not included
The orchestration layer, unit tests, cloud configuration, journals and status files of the runs, and the manuscript.

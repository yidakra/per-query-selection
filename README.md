# When Do Adaptive Retrieval Decisions Require Post-Retrieval Evidence?

**A Study in Multilingual Video Search**

Ark Deliev and Jingfen Qiao · ECIR 2027, short paper 565

The [camera-ready release](https://github.com/yidakra/per-query-selection/releases/tag/v1.0.0)
collects the code and results used in the paper. Start with the [exact routing prompts](results/camera_ready/prompts.md),
[paired policy comparisons](results/camera_ready/paired.json), or [per-request retrieval timings](results/camera_ready/timing.json).
The [analysis guide](analysis/README.md) explains how to rerun the experiments.

Code and results for a study of **adaptive retrieval decisions in multilingual video search**: does
deciding which evidence channel to search, which query formulation to run and which language to ask
in require evidence from the candidate rankings, or is evidence available before retrieval enough?
Experiments run on MultiVENT 2.0, with robustness checks on MSR-VTT-1kA and MVEB.

`reports/task_definition.md` defines the decisions, collections, judgments, query sets, evaluation
protocol and predictor families, and is the place to start. `reports/evidence.md` records every
result with its caveats and the artifact it comes from. `reports/qpp_baselines.md` is a note on the
single-predictor baselines.

**Names used in files and notes.** The three decisions are *channel* (speech transcript, on-screen
text, frames), *formulation* (the original query and its rewritings) and *language*. File names and
older notes call the formulation decision `variant`; its pre-registration calls the per-query
selection "Task B" and the seven-formulation robustness check "Task A". `source` in the MSR-VTT files
is the document-side evidence source, which is the channel decision on that collection. `pre` and
`corpus` mean predictors computed before retrieval from query and corpus statistics; `post` and
`outcome` mean predictors read from the candidate rankings.

## Paper results and where they come from

The [camera-ready analyses](analysis/README.md) reproduce the direct comparisons between
predictor families, the query-only routing controls and the retrieval-time measurements.
Their outputs are in `results/camera_ready/`.

Every number in the paper is computed by a script in `src/multivent2/` and stored in
`results/ablations/`. Each script's docstring gives its exact command line.

| Result in the paper | Script | Artifact |
|---|---|---|
| Main table, channel decision: learner over retrieval-outcome features (0.4131, +7.59) | `mv2_channel_select.py` | `mv2_channel_select_dense_m3_grouped.json` |
| Main table, channel decision: same learner over corpus statistics (+0.74), and the best single pre- and post-retrieval predictor | `mv2_qpp_prechannel.py --single` | `mv2_qpp_prechannel_single.json` |
| Main table, formulation decision (outcome; with and without method indicator) | `mv2_variant_select_learned.py` | `mv2_variant_select_learned_centred{,_nomethod}.json` |
| Main table, formulation decision (corpus statistics) | `mv2_variant_corpus_features.py`, then `mv2_variant_select_learned.py --features mv2_variant_features_corpus.json` | `mv2_variant_select_learned_corpus.json` |
| Main table, language decision (outcome / corpus statistics) | `mv2_language_select_learned.py` | `mv2_language_select_learned{,_corpus}.json` |
| Single predictors on the channel cells (0 of 33, equivalence, score-only, BERT-QPP) | `mv2_qpp_table.py`, `mv2_row_inference.py`, `mv2_table1.py --nested` | `mv2_row_inference.json`, `mv2_table1_nested_grouped.md` |
| Single predictors on the language decision | `mv2_axis_inference.py` | `mv2_axis_inference.json` |
| Single predictors and fusion baselines on the formulation decision | `mv2_variant_selection.py` | `mv2_variant_selection_full.json` |
| Test of the best single post-retrieval predictor on the formulation decision | `mv2_variant_single_test.py` | `mv2_variant_single_test.json` |
| Query-only LLM on the formulation decision | `mv2_llm_formulation.py` | `mv2_llm_formulation.json` |
| Query-only LLM on the channel and language decisions | `mv2_llm_router.py` | `mv2_llm_router{,_binary}.json` |
| Fusing all languages | `mv2_plan_additions.py` | `mv2_plan_additions.json` |
| Answer quality of the formulation picks | `mv2_rag_nuggets.py`, `mv2_variant_nugget_tests.py` | `rag/variant_vs_original_tests.json` |
| Robustness: translated, caption and union indexes | `mv2_qpp_table.py`, `mv2_row_inference.py` | `mv2_row_inference_{en,supcap,supcap27b,supcap_plus}.json` |
| Robustness: seven query formulations | `mv2_variant_task_a.py` | `mv2_row_inference_va_*.json` |
| Robustness: MSR-VTT-1kA | `mv2_msrvtt_source_replication.py` | `mv2_msrvtt_source_replication*.json` |
| Robustness: MVEB | `mv2_mveb_selection.py` | `mv2_mveb_selection.json` |
| Robustness: stronger speech channel | `mv2_rerank_channel.py`, `mv2_plaidx_channel.py`, `mv2_channel_select.py` | `mv2_channel_select_{mt,rr,plaidx,plaidx_ocrm3}_grouped.json` |
| Robustness: corpus statistics on the stronger speech channels | `mv2_qpp_prechannel.py --single --channel ...` | `mv2_qpp_prechannel_single_{mt,rr,plaidx,plaidx_ocrm3}.json` |
| Oracle audit (split labels) | `mv2_axis_goldsplit.py`, `mv2_variant_goldsplit.py` | `mv2_axis_goldsplit_*.json` |

Inputs that are generated rather than shipped: query rewritings (`mv2_generate_variants.py`, six
QueryGym methods, five samples each, Qwen2.5-7B-Instruct at temperature 0.6) and query translations
(`mv2_translate_queries.py`, NLLB-200 600M). The per-candidate outcomes that the formulation
experiments read, `mv2_variant_features_full.json` (written by `mv2_variant_selection.py
--save-features`) and `mv2_variant_features_corpus.json`, are shipped gzipped next to the other
artifacts; the scripts read either form.

The MSR-VTT-1kA check reuses retrieval components cached during the Q2E reproduction and imports two
helpers from `src/evaluation/` that in turn load code from the Q2E authors' repository, expected at
`external/q2e_official` (not included). Every other result runs from this repository and the data
below.

## Data

Place the MultiVENT 2.0 test release (queries, judgments, speech and on-screen text, shipped runs) in
`data/multivent2/`. `data/` is not version-controlled. The two caption sets from Qwen3.5-9B and
Qwen3.5-27B used in the robustness checks were provided by their authors and are not redistributed;
the scripts that read them are included.

## Environment

```bash
uv venv --python 3.10 .venv-eval
source .venv-eval/bin/activate
uv pip install -r env/requirements-eval.txt
```

`environment/` records the Python version, the full package list and the hardware the results were
produced on.

## Layout

- `src/multivent2/`: the experiments behind the paper. Shared modules: `mv2_io.py` (file formats),
  `mv2_eval.py` (nDCG), `mv2_ab.py` and `mv2_channels.py` (cells and channel runs),
  `mv2_qpp_predictors.py` (predictor suite), `mv2_nested_calibration.py` (operating-point selection),
  `retrieve.py` (retrieval-outcome features).
- `src/evaluation/`: four helper modules the MSR-VTT check imports.
- `results/ablations/`: result artifacts (JSON, the main ones with a markdown twin) and experiment
  notes (`*_findings.md`, `mv2_variant_prereg.md`).
- `reports/`: task definition, evidence record, note on the single-predictor baselines.
- `env/`, `environment/`: requirements, and the versions and hardware of the final runs.

The repository's history before October 2026 also holds the project's first phase, adaptive routing
over a reproduced Q2E pipeline, which the paper does not use.

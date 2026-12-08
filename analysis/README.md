# Analyses for the ECIR 2027 revision

The original paper evaluates 2,546 MultiVENT 2.0 queries in 536 connected groups. These scripts use the existing retrieval code and experiment inputs. The aggregate results and observed timing samples are in `results/camera_ready/`. The queried videos, transcripts and benchmark queries stay in the original dataset.

## Reproduce the comparisons

Use the experiment Python environment and a populated checkout with the resources listed in the repository README. From its root, run

```sh
python analysis/paired.py . results/camera_ready/paired.json
python analysis/language_mentions.py . results/camera_ready/language_mentions.json
python analysis/channel_timing.py . results/camera_ready/channel_timing.json
```

The paired script requires both `mv2_variant_features_full.json` and `mv2_variant_features_corpus.json` under `results/ablations/`. It verifies each reconstructed pre- and post-retrieval mean against the original result file. The unit of resampling is a connected group, with query-weighted means, 10,000 draws for each test and confidence interval, and Holm adjustment over the four direct comparisons. The percentile intervals themselves are unadjusted.

The language-mention audit uses whole-word, case-insensitive matches for the five candidate language names and eight related terms. Each of the 171 matched queries was inspected in context. Only one match used a candidate language as the language of content. Nationality and place adjectives alone did not meet that criterion. The model input was the original English text. Subgroup effects are descriptive.

## Timings

The channel benchmark samples 256 distinct queries. It starts with the three top-1,000 rankings in memory and ends with the top ten fused documents. It pairs the policy fitted outside the query's fold with the fixed subset from the same fold. The experiment includes sorting, feature extraction and prediction where needed. It excludes retrieval of the input lists.

The query-text benchmark requires the transcript embedding cache at `runs/embcache/asr_bge-m3.npz`. To build it once, start from the repository root with the MultiVENT test queries and judgments in `data/multivent2/`. If you already have `data/multivent2/asr_text.jsonl`, skip extraction. Otherwise, place the benchmark's transcript archive at `data/multivent2/raw/features/test/whisper_asr.zip` and run:

```sh
python src/multivent2/mv2_extract_text.py --which asr
```

Build the cache on a CUDA machine, setting `--gpu` to the physical index of the GPU you intend to use. The builder also writes an English ranked list and its timing metadata to the output directory.

```sh
mkdir -p runs/embcache
python src/multivent2/mv2_dense_channel.py --which asr --model BAAI/bge-m3 --gpu 0 \
  --save-embeddings runs/embcache/asr_bge-m3.npz --out runs/embcache/asr_dense_bge-m3.json
```

Once the cache, four translated query CSVs and `data/multivent2/query_variants.jsonl` are in place, run the CPU benchmark from the repository root:

```sh
python analysis/timing.py . results/camera_ready/timing.json
```

The query-text benchmark samples 24 distinct queries with complete candidate pools plus one disjoint warm-up. For every query it runs all three policies in random order on a four-thread AMD EPYC-Genoa CPU. Each request encodes its candidates in a single batch, searches all 175,716 transcript windows across 109,488 documents, and materializes the top 1,000 for each candidate. The original FP16 index is loaded into FP32 once. The result measures query encoding and retrieval with a warm model and index. It excludes rewriting, translation, policy fitting, ranking selection, and file or network I/O. Per-request timings depend on query lengths, hardware and batching.

`language_throughput.json` copies model, index and timing fields from the five original `asr_dense_bge-m3*_meta.json` files. Those numbers measure batch throughput. The separate `timing.json` records single-request measurements.

## Query-only language model

The seven-way prompt lists every channel subset used in the main experiment. It makes a single number the answer and defaults to the training-fold fixed subset for an invalid response. The language control removes the matching-language hint and otherwise uses the original prompt verbatim. It also reruns the original prompt on the same host. Both experiments used Ollama, Qwen2.5-7B-Instruct Q4_K_M, temperature zero and an eight-token output limit. The scripts verify the model manifest against the digest of the original experiment. Collecting choices uses only the query text. Separate scoring commands join the saved choices to the original rankings and relevance judgments.

`results/camera_ready/prompts.md` lists the prompts verbatim. The compressed file
`routing_decisions.jsonl.gz` preserves the query ID, raw response and parsed choice for
each new run. All three cover the same 2,546 queries. The controls ran with Ollama 0.40.21
on an Apple M4 Pro.

```sh
queries=data/multivent2/multivent_2_test_queries.csv
dest=results/camera_ready
python analysis/seven_channel.py collect "$queries" "$dest/seven_choices.jsonl"
python analysis/seven_channel.py score . "$dest/seven_choices.jsonl" "$dest/seven_channel.json"
python analysis/language_hint.py collect "$queries" "$dest/nohint_choices.jsonl"
python analysis/language_hint.py collect --with-hint "$queries" "$dest/hinted_choices.jsonl"
python analysis/language_hint.py score . "$dest/nohint_choices.jsonl" "$dest/hinted_choices.jsonl" "$dest/language_hint.json"
```

## Original experiment sources

The exact original prompts are in `src/multivent2/mv2_llm_router.py` (channel and language). Source tables for the additional collections are `results/ablations/mv2_msrvtt_source_replication.json` and `results/ablations/mv2_mveb_selection.json`. The external review archive also serves the [original experiment README](https://anonymous.4open.science/r/per-query-selection-36C2/README.md) and [original channel and language prompts](https://anonymous.4open.science/r/per-query-selection-36C2/src/multivent2/mv2_llm_router.py).

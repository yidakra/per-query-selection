"""Time one request at a time with the original cached ASR index and query texts.

Run in the experiment environment. This measures warm query encoding and retrieval,
including materialization of ranked results. Translation and rewriting are offline.
"""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--queries", type=int, default=24)
    args = parser.parse_args()
    root = args.checkout.resolve()
    sys.path.insert(0, str(root / "src/multivent2"))
    from mv2_io import load_queries
    from mv2_language_selection import QCSV
    from mv2_variant_selection import load_pool, METHODS

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    data = root / "data/multivent2"
    texts = {lang: load_queries(str(data / path)) for lang, path in QCSV.items()}
    pool = load_pool(str(data / "query_variants.jsonl"), 5)
    eligible = sorted(q for q in set.intersection(*(set(xs) for xs in texts.values()))
                      if all((q, m, s) in pool for m in METHODS for s in range(5)))
    rng = random.Random(565)
    sample = rng.sample(eligible, args.queries + 1)
    with np.load(root / "runs/embcache/asr_bge-m3.npz") as cache:
        vectors = torch.from_numpy(cache["D"]).float()
        owner = torch.from_numpy(cache["owner"].astype(np.int64))
        ids = cache["doc_ids"].tolist()
    model = SentenceTransformer("BAAI/bge-m3", device="cpu").eval()
    def retrieve(batch):
        query = model.encode(batch, batch_size=len(batch), normalize_embeddings=True,
                             convert_to_tensor=True, show_progress_bar=False)
        sims = query @ vectors.T
        scores = torch.full((len(batch), len(ids)), -1e4)
        scores.scatter_reduce_(1, owner.expand(len(batch), -1), sims, reduce="amax")
        vals, indices = torch.topk(scores, 1000, dim=1)
        return [{ids[i]: v for i, v in zip(ix, vs)}
                for ix, vs in zip(indices.tolist(), vals.tolist())]
    samples = []
    with torch.inference_mode():
        for i, q in enumerate(sample):
            original = texts["en"][q]
            batches = {"fixed": [original], "language": [texts[l][q] for l in
                       ("en", "zh", "ko", "ru", "ar")], "formulation": [original] +
                       [pool[(q, m, s)] for m in METHODS for s in range(5)]}
            order = list(batches)
            rng.shuffle(order)
            seconds = {}
            for label in order:
                start = time.perf_counter()
                runs = retrieve(batches[label])
                seconds[label] = time.perf_counter() - start
                assert len(runs) == len(batches[label]) and all(len(r) == 1000 for r in runs)
                del runs
            if i:
                samples.append(dict(qid=q, seconds=seconds, order=order))
            print(i, seconds, file=sys.stderr, flush=True)
    metrics = {k: dict(median=float(np.median([s["seconds"][k] for s in samples])),
                       p90=float(np.percentile([s["seconds"][k] for s in samples], 90)))
               for k in ("fixed", "language", "formulation")}
    measured = sample[1:]
    lengths = {}
    for label, inputs in [("original", [texts["en"][q] for q in measured]),
                          ("rewrites", [pool[(q, m, s)] for q in measured
                                        for m in METHODS for s in range(5)])]:
        sizes = [len(tokens) for tokens in model.tokenizer(inputs)["input_ids"]]
        lengths[label] = dict(n=len(sizes), median=float(np.median(sizes)),
                              p90=float(np.percentile(sizes, 90)), max=max(sizes))
    out = dict(seed=565, warmup=sample[0], population=len(eligible), model="BAAI/bge-m3",
               model_max_seq_length=model.max_seq_length, topk=1000, documents=len(ids),
               windows=len(owner), device="cpu", threads=4, torch=torch.__version__,
               platform=platform.platform(), samples=samples, seconds=metrics, tokens=lengths)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

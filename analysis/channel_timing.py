"""Time channel selection and fusion on the original in-memory rankings."""
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

root, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(root.resolve() / "src/multivent2"))
from mv2_channel_select import features, load_cell, mk
from mv2_channels import fuse
from mv2_io import load_qrels, load_run
from mv2_qsd import event_groups

data = root / "data/multivent2"
channels, _, policies, qids, x, y, _ = load_cell(["asr=asr_dense_bge-m3.json"])
runs = {name: load_run(str(data / file)) for name, file in channels.items()}
qrels, _ = load_qrels(str(data / "multivent_2_test_judgments.jsonl"))
groups = np.asarray(event_groups(qids, qrels))
models, fixed = {}, {}
for tr, te in GroupKFold(5).split(x, groups=groups):
    model = mk().fit(x[tr], y[tr])
    fixed_name = policies[y[tr].mean(axis=0).argmax()]
    for i in te:
        models[qids[i]], fixed[qids[i]] = model, fixed_name

def ranking(q, adaptive):
    if adaptive:
        row, _ = features(runs, [q])
        selected = policies[models[q].predict(row).argmax()]
    else:
        selected = fixed[q]
    weights = {channel: channel in selected.split("+") for channel in channels}
    scores = fuse(runs, weights, [q])[q]
    return sorted(scores, key=scores.get, reverse=True)[:10]

rng = random.Random(565)
order = rng.sample(qids, 257)
samples = []
for i, q in enumerate(order):
    modes = [False, True]
    rng.shuffle(modes)
    sample = {"qid": q}
    for adaptive in modes:
        start = time.perf_counter_ns()
        top = ranking(q, adaptive)
        ms = (time.perf_counter_ns() - start) / 1e6
        assert len(top) == 10
        sample["adaptive_ms" if adaptive else "fixed_ms"] = ms
    if i:
        samples.append(sample)
out = dict(seed=565, platform=platform.platform(), warmup=order[0], n=len(samples),
           base_retrieval="precomputed in memory", samples=samples,
           median_ms={k: float(np.median([s[k] for s in samples]))
                      for k in ("fixed_ms", "adaptive_ms")})
output.write_text(json.dumps(out, indent=2) + "\n")

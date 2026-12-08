"""Reproduce the direct ridge comparisons from a populated per-query-selection checkout.

Run with its Python environment: python paired.py /path/to/checkout output.json
Each comparison checks its two policy means against the archived experiment.
"""
import argparse
import gc
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold


def channel_inputs(qids, query_text):
    from mv2_qpp_prechannel import TEXT, build_index
    from mv2_qpp_predictors import pre_retrieval_suite

    blocks = []
    for channel in ("asr", "ocr", "cap"):
        index = build_index(TEXT[channel])
        block = []
        for qid in qids:
            scores = pre_retrieval_suite(query_text[qid].lower().split(), index)
            block.append([scores[name] for name in sorted(scores)])
        blocks.append(block)
        del index
    return np.hstack(blocks)


def channel_pairs(data, qrels):
    from mv2_channel_select import load_cell, nested_selection
    from mv2_io import load_queries
    from mv2_qsd import event_groups

    query_text = load_queries(str(data / "multivent_2_test_queries.csv"))
    first_ids = None
    for label, speech in [("channel", "asr_dense_bge-m3.json"),
                          ("reranked_channel", "asr_rerank_v2m3_mt.json")]:
        _, _, _, qids, post_x, y, _ = load_cell(["asr=" + speech])
        if first_ids is None:
            pre_x = channel_inputs(qids, query_text)
            first_ids = qids
        assert qids == first_ids
        groups = np.asarray(event_groups(qids, qrels))
        folds = list(GroupKFold(5).split(y, groups=groups))
        pre, post = [nested_selection(x, y, splits=folds)[3] for x in (pre_x, post_x)]
        yield label, pre, post, groups


def formulation_pairs(abl, qrels):
    from mv2_channel_select import mk
    from mv2_io import load_json
    from mv2_qsd import event_groups

    qids = labels = y = groups = None
    policies = []
    for file in ("mv2_variant_features_corpus.json", "mv2_variant_features_full.json"):
        rows = sorted(load_json(str(abl / file))["rows"],
                      key=lambda row: (row["qid"], row["label"]))
        keys = [(row["qid"], row["label"]) for row in rows]
        ids = sorted({key[0] for key in keys})
        options = sorted({key[1] for key in keys})
        assert keys == list(itertools.product(ids, options))
        utilities = np.array([r["ndcg10"] for r in rows]).reshape(len(ids), len(options))
        if qids is None:
            qids, labels, y = ids, options, utilities
            groups = np.asarray(event_groups(qids, qrels))
        assert (ids, options) == (qids, labels)
        np.testing.assert_allclose(utilities, y, rtol=0, atol=1e-12)
        x = np.array([r["x"] for r in rows]).reshape(len(ids), len(options), -1)
        x -= x.mean(axis=1, keepdims=True)
        centered_y = y - y.mean(axis=1, keepdims=True)
        selected = np.empty(len(qids))
        for train, test in GroupKFold(5).split(x, groups=groups):
            model = mk().fit(x[train].reshape(-1, x.shape[-1]), centered_y[train].ravel())
            score = model.predict(x[test].reshape(-1, x.shape[-1])).reshape(len(test), -1)
            selected[test] = y[test, score.argmax(axis=1)]
        policies.append(selected)
    return "formulation", *policies, groups


def language_pairs(data, qrels):
    from mv2_ab import per_query_ndcg
    from mv2_channel_select import nested_selection
    from mv2_io import load_queries, load_run
    from mv2_language_select_learned import LANGS, SUFFIX, overlap
    from mv2_language_selection import QCSV
    from mv2_qpp_prechannel import build_index
    from mv2_qpp_predictors import PRE_RETRIEVAL, pre_retrieval_suite
    from mv2_qsd import event_groups
    from retrieve import FEATURE_ORDER, conf_features

    index = build_index("asr_text.jsonl")
    qids = sorted(qrels)
    pre, post, targets, tops = [], [], [], []
    for lang in LANGS:
        run = load_run(str(data / ("asr_dense_bge-m3" + SUFFIX[lang] + ".json")))
        assert set(qids) <= run.keys()
        text = load_queries(str(data / QCSV[lang]))
        util = per_query_ndcg(qrels, run)
        targets.append([util.get(q, 0.) for q in qids])
        pre_rows, post_rows, top_rows = [], [], []
        for q in qids:
            f = pre_retrieval_suite(text[q].lower().split(), index)
            pre_rows.append([f[k] for k in PRE_RETRIEVAL])
            f = conf_features(list(run[q].values()))
            post_rows.append([f[k] for k in FEATURE_ORDER])
            top_rows.append(sorted(run[q], key=run[q].get, reverse=True)[:100])
        pre.append(pre_rows)
        post.append(post_rows)
        tops.append(top_rows)
        del run
    for a, b in itertools.combinations(tops, 2):
        post.append([[overlap(i, j, k) for k in (10, 100)] for i, j in zip(a, b)])
    y = np.array(targets).T
    groups = np.asarray(event_groups(qids, qrels))
    folds = list(GroupKFold(5).split(y, groups=groups))
    policies = [nested_selection(np.hstack(x), y, splits=folds)[3] for x in (pre, post)]
    return "language", *policies, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.checkout.resolve()
    sys.path.insert(0, str(root / "src/multivent2"))
    from mv2_io import load_qrels
    from mv2_row_inference import group_stats, holm

    data, abl = root / "data/multivent2", root / "results/ablations"
    qrels, _ = load_qrels(str(data / "multivent_2_test_judgments.jsonl"))
    def archived(name):
        return json.loads((abl / (name + ".json")).read_text())
    expected = {}
    for label, suffix in [("channel", ""), ("reranked_channel", "_rr")]:
        sets = archived("mv2_qpp_prechannel_single" + suffix)["sets"]
        expected[label] = [sets[k]["achieved"] for k in
                           ("pre @ asr+ocr+cap (all, surrogate)", "conf30 (paper baseline)")]
    expected["formulation"] = [archived("mv2_variant_select_learned_" + s)["selected"]
                               for s in ("corpus", "centred_nomethod")]
    expected["language"] = [archived("mv2_language_select_learned" + s)["routed"]
                            for s in ("_corpus", "")]
    out = {}
    def comparisons():
        yield formulation_pairs(abl, qrels)
        yield from channel_pairs(data, qrels)
        yield language_pairs(data, qrels)

    for label, pre, post, groups in comparisons():
        np.testing.assert_allclose([pre.mean(), post.mean()], expected[label], atol=1e-8, rtol=0)
        p, diff, lo, hi = group_stats(post - pre, groups, n_draws=10000)
        out[label] = dict(pre=pre.mean(), post=post.mean(), difference=diff,
                          ci95=[lo, hi], p_one_sided=p, n=len(groups), groups=len(set(groups)))
        print(label, out[label], flush=True)
        gc.collect()
    for result, adj in zip(out.values(), holm(np.array([r["p_one_sided"] for r in out.values()]))):
        result["p_holm"] = adj
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

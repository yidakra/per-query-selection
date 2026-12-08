"""Repeat the original LLM language policy after removing only the matching-language hint."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from seven_channel import DIGEST, MODEL, collect_replies

PROMPT = """You route search queries over a collection of news videos. The videos are in English, Chinese, Korean, Russian and Arabic. The query can be issued in its original English or translated into one of those languages before searching.

Query: "{query}"

In which language should this query be issued? Reply with exactly one word: English, Chinese, Korean, Russian, or Arabic."""
NAMES = {"english": "en", "chinese": "zh", "korean": "ko", "russian": "ru", "arabic": "ar"}
HINT = "; asking in the language the relevant videos speak usually works best"
HINTED = PROMPT.replace("before searching.", "before searching" + HINT + ".")


def parse_language(raw):
    return next((code for name, code in NAMES.items() if name in raw.lower()), None)


def score(root, choices, control, output):
    import numpy as np
    sys.path.insert(0, str(root.resolve() / "src/multivent2"))
    from mv2_ab import per_query_ndcg
    from mv2_io import load_qrels, load_run
    from mv2_language_select_learned import SUFFIX
    from mv2_llm_router import LANG_PROMPT
    from mv2_qsd import event_groups
    from mv2_row_inference import group_stats

    assert LANG_PROMPT.replace("{q}", "{query}") == HINTED
    data = root / "data/multivent2"
    qrels, _ = load_qrels(str(data / "multivent_2_test_judgments.jsonl"))
    qids = sorted(qrels)
    grp = np.array(event_groups(qids, qrels))
    orig = {r["qid"]: r["lang"] for r in map(json.loads, (root / "results/ablations" /
            "mv2_llm_router_choices.jsonl").read_text().splitlines())}
    new = {r["qid"]: r["policy"] for r in map(json.loads, choices.read_text().splitlines())}
    repeat = {r["qid"]: r["policy"] for r in map(json.loads, control.read_text().splitlines())}
    assert set(new) == set(orig) == set(repeat) == set(qids)
    values = {l: per_query_ndcg(qrels, load_run(str(data / f"asr_dense_bge-m3{s}.json")))
              for l, s in SUFFIX.items()}
    en, original, hinted, nohint = (np.array([values[c[q] or "en"].get(q, 0.) for q in qids])
                                    for c in (dict.fromkeys(qids, "en"), orig, repeat, new))
    _, delta, lo, hi = group_stats(nohint - hinted, grp, n_draws=10000)
    out = dict(n=len(qids), model=MODEL, digest=DIGEST, prompt=PROMPT, english=en.mean(),
               original_hinted=original.mean(), hinted_replay=hinted.mean(),
               without_hint=nohint.mean(), difference=delta, ci95=[lo, hi],
               counts=Counter(x or "unparsed" for x in new.values()),
               same_choice=sum(new[q] == repeat[q] for q in qids),
               replay_agrees_with_original=sum(repeat[q] == orig[q] for q in qids))
    output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect")
    c.add_argument("queries", type=Path)
    c.add_argument("choices", type=Path)
    c.add_argument("--with-hint", action="store_true")
    s = commands.add_parser("score")
    s.add_argument("checkout", type=Path)
    s.add_argument("choices", type=Path)
    s.add_argument("control", type=Path)
    s.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect_replies(args.queries, args.choices, HINTED if args.with_hint else PROMPT,
                        parse_language)
    else:
        score(args.checkout, args.choices, args.control, args.output)

"""Query-only channel selection on the seven alternatives used by the ridge.

Collect with a local Ollama server, then score against the original evaluation runs.
"""
import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

POLICIES = ("asr", "ocr", "visual", "asr+ocr", "asr+visual", "ocr+visual", "asr+ocr+visual")
PROMPT = """You route search queries over a collection of news videos in many languages.
You can search the speech transcript, the text visible on screen, and visual frames.
When several channels are selected, the system combines their rankings.
Choose the most useful search for this query.

1. Speech
2. On-screen text
3. Visual frames
4. Speech and on-screen text
5. Speech and visual frames
6. On-screen text and visual frames
7. Speech, on-screen text and visual frames

Query: "{query}"

Reply with just the number of your choice."""
MODEL = "qwen2.5:7b"
DIGEST = "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"


def parse_channel(raw):
    match = re.fullmatch(r"([1-7])[.)]?", raw)
    return POLICIES[int(match[1]) - 1] if match else None


def collect_replies(queries_path, choices, prompt, parse):
    endpoint = "http://localhost:11434"
    with urllib.request.urlopen(endpoint + "/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    assert any(m["name"] == MODEL and m["digest"] == DIGEST for m in models)
    queries = list(csv.DictReader(queries_path.open()))
    done = set()
    if choices.exists():
        for line in choices.read_text().splitlines():
            row = json.loads(line)
            assert row["digest"] == DIGEST and row["prompt"] == prompt
            done.add(row["qid"])
    with choices.open("a", buffering=1) as output:
        for row in queries:
            qid = row["Query_id"]
            if qid in done:
                continue
            payload = dict(model=MODEL, stream=False, options=dict(temperature=0, num_predict=8),
                           messages=[dict(role="user", content=prompt.format(query=row["query"]))])
            req = urllib.request.Request(endpoint + "/api/chat", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=120) as response:
                        raw = json.load(response)["message"]["content"].strip()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            choice = parse(raw)
            output.write(json.dumps(dict(qid=qid, raw=raw, policy=choice, digest=DIGEST,
                                         prompt=prompt)) + "\n")


def score(root, choices, output):
    import numpy as np
    from sklearn.model_selection import GroupKFold
    sys.path.insert(0, str(root.resolve() / "src/multivent2"))
    from mv2_channel_select import load_cell
    from mv2_io import load_qrels
    from mv2_qsd import event_groups
    from mv2_row_inference import group_stats

    _, _, policies, qids, _, y, _ = load_cell(["asr=asr_dense_bge-m3.json"])
    assert tuple(policies) == POLICIES
    qrels, _ = load_qrels(str(root / "data/multivent2/multivent_2_test_judgments.jsonl"))
    groups = np.asarray(event_groups(qids, qrels))
    records = [json.loads(row) for row in choices.read_text().splitlines()]
    choices_by_id = {r["qid"]: r["policy"] for r in records}
    assert len(records) == len(qids) and choices_by_id.keys() == set(qids)
    fixed = np.empty(len(y))
    routed = np.empty(len(y))
    for tr, te in GroupKFold(5).split(y, groups=groups):
        baseline = y[tr].mean(axis=0).argmax()
        fixed[te] = y[te, baseline]
        for i in te:
            choice = choices_by_id[qids[i]]
            routed[i] = y[i, policies.index(choice) if choice else baseline]
    diff = routed - fixed
    _, mean, lo, hi = group_stats(diff, groups, n_draws=10000)
    out = dict(model=MODEL, digest=DIGEST, prompt=PROMPT, options=policies,
               default=fixed.mean(), routed=routed.mean(), difference=mean, ci95=[lo, hi],
               n=len(y), counts=Counter(r["policy"] or "unparsed" for r in records))
    output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect")
    c.add_argument("queries", type=Path)
    c.add_argument("choices", type=Path)
    s = commands.add_parser("score")
    s.add_argument("checkout", type=Path)
    s.add_argument("choices", type=Path)
    s.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect_replies(args.queries, args.choices, PROMPT, parse_channel)
    else:
        score(args.checkout, args.choices, args.output)

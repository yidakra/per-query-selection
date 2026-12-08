"""Reproduce the descriptive language-name audit in the camera-ready draft."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "src/multivent2"))
from mv2_io import load_qrels, load_run
from mv2_ab import per_query_ndcg
from mv2_language_select_learned import SUFFIX

data = root / "data/multivent2"
with (data / "multivent_2_test_queries.csv").open() as f:
    queries = {r["Query_id"]: r["query"] for r in csv.DictReader(f)}
choices = {r["qid"]: r["lang"] for r in map(json.loads, (root / "results/ablations" /
           "mv2_llm_router_choices.jsonl").read_text().splitlines())}
qrels, _ = load_qrels(str(data / "multivent_2_test_judgments.jsonl"))
languages = re.compile(r"\b(english|chinese|korean|russian|arabic|mandarin|cantonese|hangul|"
                       r"hangeul|arabophone|anglophone|sinophone|russophone)\b", re.I)
matched = {q for q, query in queries.items() if languages.search(query)}
# All matches were read in context. This query names the language used in a tweet.
explicit = {"test_pt2_query_1052"}
assert explicit <= matched and set(queries) == set(choices) == set(qrels)
scores = {l: per_query_ndcg(qrels, load_run(str(data / f"asr_dense_bge-m3{s}.json")))
          for l, s in SUFFIX.items()}
sets = {"explicit_content_language": explicit, "other_lexical_matches": matched - explicit,
        "no_lexical_match": queries.keys() - matched, "all_except_explicit": queries.keys() - explicit}
result = {}
for label, ids in sets.items():
    ids = sorted(ids)
    en = np.mean([scores["en"].get(q, 0.) for q in ids])
    routed = np.mean([scores[choices[q]].get(q, 0.) for q in ids])
    result[label] = dict(n=len(ids), english=en, routed=routed, difference=routed-en)
result["explicit_choice"] = choices[next(iter(explicit))]
overall = np.mean([scores[choices[q]].get(q, 0.) for q in queries])
reference = json.loads((root / "results/ablations/mv2_llm_router.json").read_text())
np.testing.assert_allclose(overall, reference["language"]["routed"], atol=1e-10, rtol=0)
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")

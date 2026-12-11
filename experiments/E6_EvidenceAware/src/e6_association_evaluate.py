import csv
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

ROOT = Path("experiments/E6_EvidenceAware")
DATA = ROOT / "data/pilot/ground_truth.csv"
PRED = ROOT / "results/pilot/inferred_actions.csv"
OUT = ROOT / "results/pilot/association_evaluation.json"

def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

truth = {r["event_id"]: r["action_id"] for r in read(DATA)}
groups = defaultdict(list)
assigned = set()

for row in read(PRED):
    eid = row["event_id"]
    assert eid in truth, f"Unknown event: {eid}"
    assert eid not in assigned, f"Duplicate assignment: {eid}"
    assigned.add(eid)
    groups[row["inferred_action_id"]].append(truth[eid])

assert assigned == set(truth), "Missing event assignments"

true_counts = Counter(truth.values())
true_pairs = sum(comb(n, 2) for n in true_counts.values() if n >= 2)

pred_pairs = 0
correct_pairs = 0
pure_groups = 0
weighted_purity = 0

for actions in groups.values():
    counts = Counter(actions)
    n = len(actions)
    pred_pairs += comb(n, 2) if n >= 2 else 0
    correct_pairs += sum(
        comb(k, 2) for k in counts.values() if k >= 2
    )
    pure_groups += int(len(counts) == 1)
    weighted_purity += max(counts.values())

precision = correct_pairs / pred_pairs if pred_pairs else 0
recall = correct_pairs / true_pairs if true_pairs else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

report = {
    "events": len(truth),
    "true_actions": len(true_counts),
    "inferred_groups": len(groups),
    "pure_groups": pure_groups,
    "group_purity_fraction": round(pure_groups / len(groups), 6),
    "weighted_purity": round(weighted_purity / len(truth), 6),
    "true_same_action_pairs": true_pairs,
    "predicted_same_action_pairs": pred_pairs,
    "correct_same_action_pairs": correct_pairs,
    "pairwise_precision": round(precision, 6),
    "pairwise_recall": round(recall, 6),
    "pairwise_f1": round(f1, 6)
}

OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))

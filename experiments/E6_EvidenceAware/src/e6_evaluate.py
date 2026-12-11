import csv
import json
from pathlib import Path

ROOT = Path("experiments/E6_EvidenceAware")
DATA = ROOT / "data" / "pilot"
RESULTS = ROOT / "results" / "pilot"

def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

truth = read(DATA / "ground_truth.csv")
predictions = read(RESULTS / "predictions.csv")

by_event = {r["event_id"]: r for r in truth}

actions = {}
for r in truth:
    actions[r["action_id"]] = {
        "malicious": int(r["malicious"]),
        "predecessor": r["predecessor_action_id"]
    }

true_edges = {
    (a["predecessor"], action_id)
    for action_id, a in actions.items()
    if a["malicious"] == 1 and a["predecessor"]
}

accepted = [
    r for r in predictions if int(r["accepted"]) == 1
]

correct_observation_edges = 0
same_action_edges = 0
predicted_action_edges = set()

for p in accepted:
    parent = by_event[p["parent_event_id"]]
    child = by_event[p["child_event_id"]]

    pa = parent["action_id"]
    ca = child["action_id"]

    if pa == ca:
        same_action_edges += 1
        continue

    predicted_action_edges.add((pa, ca))

    if (pa, ca) in true_edges:
        correct_observation_edges += 1

tp = len(predicted_action_edges & true_edges)
fp = len(predicted_action_edges - true_edges)
fn = len(true_edges - predicted_action_edges)

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

report = {
    "experiment": "E6-Oracle-Mapped-Diagnostic",
    "accepted_observation_edges": len(accepted),
    "same_action_observation_edges": same_action_edges,
    "correct_cross_action_observation_edges": correct_observation_edges,
    "unique_predicted_cross_action_edges": len(predicted_action_edges),
    "true_action_edges": len(true_edges),
    "action_tp": tp,
    "action_fp": fp,
    "action_fn": fn,
    "oracle_mapped_precision": round(precision, 6),
    "oracle_mapped_recall": round(recall, 6),
    "oracle_mapped_f1": round(f1, 6),
    "warning": (
        "Action IDs used only in evaluation. "
        "This is not deployable action reconstruction."
    )
}

path = RESULTS / "evaluation_report.json"
path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))

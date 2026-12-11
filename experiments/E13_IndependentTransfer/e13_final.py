import pickle
import json
import time
from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import confusion_matrix, matthews_corrcoef

root = Path("experiments/E13_IndependentTransfer")
models = Path("experiments/E5_ClosedLoop/results/causal")

with (models / "e5c56/reranker_no_gap_rank.pkl").open("rb") as f:
    ranker = pickle.load(f)

with (models / "e5c58/compatible_gate.pkl").open("rb") as f:
    gate = pickle.load(f)

assert len(ranker["features"]) == 10
assert len(gate["features"]) == 14

start = time.time()

df = pd.read_csv(root / "e13_detector_selected.csv")

df = df.sort_values(
    ["timestamp", "event_id"]
).reset_index(drop=True)

# Shared anomaly-selected input.
# This bypasses the original synthetic detector.
budget = min(
    len(df),
    round(1.5 * (df.signal >= 0.65).sum())
)

selected = df.sort_values(
    ["detector_probability", "event_id"],
    ascending=[False, True]
).head(budget)

selected = selected.sort_values(
    ["timestamp", "event_id"]
).reset_index(drop=True)

print("Selected events:", len(selected), flush=True)

events = list(selected.itertuples(index=False))

by_src = defaultdict(deque)
by_dst = defaultdict(deque)

node_scores = {}
accepted_scores = {}

total_candidates = 0
eligible = 0
accepted = 0

def recent(q, t):
    while q and events[q[0]].timestamp < t - 90:
        q.popleft()
    return q

for i, c in enumerate(events):

    t = c.timestamp

    ids = set(recent(by_src[c.source_host], t))
    ids.update(recent(by_dst[c.source_host], t))
    ids.update(recent(by_dst[c.destination_host], t))

    ids = [
        j for j in ids
        if 0 < t - events[j].timestamp <= 90
    ]

    ids.sort(
        key=lambda j: (
            t - events[j].timestamp,
            events[j].event_id
        )
    )

    if ids:
        eligible += 1
        n = len(ids)
        total_candidates += n

        X = np.asarray([
            [
                (t-events[j].timestamp)/90.0,
                float(events[j].source_host == c.source_host),
                float(events[j].destination_host == c.destination_host),
                float(events[j].destination_host == c.source_host),
                float(events[j].source_host == c.destination_host),
                float(events[j].sensor == c.sensor),
                float(events[j].event_type == c.event_type),
                float(events[j].signal),
                float(c.signal),
                n/50.0
            ]
            for j in ids
        ], dtype=float)

        scores = ranker["model"].decision_function(X)

        order = sorted(
            range(n),
            key=lambda k: (-float(scores[k]), k)
        )

        best = order[0]
        p = events[ids[best]]

        top = float(scores[best])
        second = float(scores[order[1]]) if n > 1 else top

        v = X[best]

        G = np.asarray([[
            top,
            top-second,
            float(np.mean(scores)),
            float(np.std(scores)),
            float(np.log1p(n)),
            float(v[0]),
            float(v[7]),
            float(v[8]),
            *map(float, v[1:7])
        ]])

        prob = float(
            gate["model"].predict_proba(G)[0,1]
        )

        cutoff = 0.800 if n >= 16 else 0.725

        nodes = {
            int(p.source_host),
            int(p.destination_host),
            int(c.source_host),
            int(c.destination_host)
        }

        for node in nodes:
            node_scores[node] = max(
                node_scores.get(node, 0.0), prob
            )

        if prob >= cutoff:
            accepted += 1

            for node in nodes:
                accepted_scores[node] = max(
                    accepted_scores.get(node, 0.0), prob
                )

    by_src[c.source_host].append(i)
    by_dst[c.destination_host].append(i)

    if (i+1) % 25000 == 0:
        print(
            "Processed:", i+1,
            "Eligible:", eligible,
            "Accepted:", accepted,
            "Seconds:", round(time.time()-start,1),
            flush=True
        )

# Ground truth loaded only after reconstruction.
truth = torch.load(
    root / "orthrus_node_results.pth",
    map_location="cpu",
    weights_only=False
)

universe = sorted(truth)
universe_set = set(universe)

y = np.asarray([
    int(truth[k]["y_true"]) for k in universe
])

orth_scores = {
    k: float(truth[k]["score"])
    for k in universe
}

rows = []

def evaluate(method, pred, budget):
    pred = set(pred) & universe_set

    yp = np.asarray([
        int(k in pred) for k in universe
    ])

    tn, fp, fn, tp = confusion_matrix(
        y, yp, labels=[0,1]
    ).ravel()

    precision = tp / max(tp+fp,1)
    recall = tp / max(tp+fn,1)
    f1 = 2*tp / max(2*tp+fp+fn,1)

    row = {
        "method": method,
        "budget": budget,
        "predicted": len(pred),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "FPR": fp/max(fp+tn,1),
        "MCC": matthews_corrcoef(y,yp)
    }

    rows.append(row)
    print(row, flush=True)

def top_nodes(scores, k):
    available = [
        n for n in scores if n in universe_set
    ]

    return sorted(
        available,
        key=lambda n: (-scores[n], n)
    )[:k]

# Original ORTHRUS anomaly predictions.
evaluate(
    "ORTHRUS_original_anomaly",
    [k for k in universe if truth[k]["y_hat"] == 1],
    7
)

# Fixed matched-budget comparison.
for k in [7, 100, 500, 999]:

    evaluate(
        "ORTHRUS_score_ranking",
        top_nodes(orth_scores,k), k
    )

    evaluate(
        "Independent_DRTT_gate_ranking",
        top_nodes(node_scores,k), k
    )

# Compare actual accepted-node output against
# anomaly ranking at the same output count.
accepted_nodes = set(accepted_scores) & universe_set
k = len(accepted_nodes)

evaluate(
    "Independent_DRTT_frozen_acceptance",
    accepted_nodes, k
)

evaluate(
    "ORTHRUS_matched_acceptance_budget",
    top_nodes(orth_scores,k), k
)

pd.DataFrame(rows).to_csv(
    root / "e13_final_results.csv",
    index=False
)

pd.DataFrame([
    {
        "node": n,
        "gate_score": s,
        "accepted": int(n in accepted_scores)
    }
    for n,s in node_scores.items()
]).to_csv(
    root / "e13_node_predictions.csv",
    index=False
)

audit = {
    "test_events": len(df),
    "selected_events": len(selected),
    "eligible_children": eligible,
    "total_candidate_pairs": total_candidates,
    "accepted_links": accepted,
    "accepted_nodes_in_universe": k,
    "evaluation_nodes": len(universe),
    "malicious_nodes": int(y.sum()),
    "runtime_seconds": time.time()-start,
    "scope": "Exploratory independent adapted end-to-end transfer",
    "detector": "Independent behavioral signal and original DRTT detector",
    "ranker_retrained": False,
    "gate_retrained": False,
    "test_label_tuning": False
}

(root / "e13_final_audit.json").write_text(
    json.dumps(audit,indent=2)
)

print(json.dumps(audit,indent=2))
print("E13 COMPLETE")


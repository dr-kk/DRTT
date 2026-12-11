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


import csv

out = Path("experiments/E14_PublicEdgeValidation")
rng = np.random.default_rng(14001)

target_ids = {"16632420", "16632424"}

sample_indices = {
    i for i, e in enumerate(events)
    if str(e.event_id) in target_ids
}

assert len(sample_indices) == 2

print("Targeted children:", len(sample_indices))

records = []

for i, c in enumerate(events):

    if i not in sample_indices:
        by_src[c.source_host].append(i)
        by_dst[c.destination_host].append(i)
        continue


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


        nearest = events[ids[0]]

        def structural_features(parent,child):

            handoff = (
                parent.destination_host
                == child.source_host
            )

            nonself = (
                parent.source_host
                != parent.destination_host
                and child.source_host
                != child.destination_host
            )

            return {
                "gap_seconds":
                    int(child.timestamp-parent.timestamp),
                "directed_handoff":int(handoff),
                "nonself_handoff":int(handoff and nonself),
                "same_source":int(
                    parent.source_host==child.source_host
                ),
                "same_destination":int(
                    parent.destination_host
                    ==child.destination_host
                ),
                "reverse_handoff":int(
                    parent.source_host
                    ==child.destination_host
                )
            }

        for method,parent in [
            ("DRTT",p),
            ("Nearest",nearest)
        ]:

            records.append({
                "method":method,
                "parent_event_id":parent.event_id,
                "child_event_id":c.event_id,
                "parent_source":parent.source_host,
                "parent_destination":parent.destination_host,
                "child_source":c.source_host,
                "child_destination":c.destination_host,
                "parent_operation":parent.event_type,
                "child_operation":c.event_type,
                "candidate_count":n,
                "drtt_gate_probability":prob,
                "drtt_accepted":int(prob>=cutoff),
                **structural_features(parent,c)
            })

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


result = pd.DataFrame(records)

result.to_csv(
    out/"e14b_sampled_event_links.csv",
    index=False
)

rows = []

for subset,frame in [
    ("All eligible",result),
    ("DRTT accepted children",
        result[result.drtt_accepted==1]),
    ("DRTT rejected children",
        result[result.drtt_accepted==0])
]:

    for method,g in frame.groupby("method"):

        rows.append({
            "subset":subset,
            "method":method,
            "links":len(g),
            "directed_handoff_rate":
                float(g.directed_handoff.mean()),
            "nonself_handoff_rate":
                float(g.nonself_handoff.mean()),
            "same_source_rate":
                float(g.same_source.mean()),
            "same_destination_rate":
                float(g.same_destination.mean()),
            "mean_gap_seconds":
                float(g.gap_seconds.mean()),
            "temporal_violations":
                int(((g.gap_seconds<=0) |
                     (g.gap_seconds>90)).sum())
        })

summary = pd.DataFrame(rows)

summary.to_csv(
    out/"e14b_structural_results.csv",
    index=False
)

audit = {
    "population_events":len(events),
    "sampled_children":len(sample_indices),
    "eligible_sampled_children":eligible,
    "accepted_sampled_children":accepted,
    "sample_seed":14001,
    "candidate_history_preserved":True,
    "ranker_retrained":False,
    "gate_retrained":False,
    "runtime_seconds":time.time()-start,
    "scope":"Report-associated targeted reconstruction",
    "causal_accuracy_evaluated":False
}

(out/"e14b_audit.json").write_text(
    json.dumps(audit,indent=2)
)

print(summary.to_string(index=False))
print(json.dumps(audit,indent=2))
print("E14-B TARGETED RECONSTRUCTION COMPLETE")


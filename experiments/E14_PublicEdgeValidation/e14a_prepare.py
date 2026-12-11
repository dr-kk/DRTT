from pathlib import Path

src = Path(
    "experiments/E13_IndependentTransfer/e13_final.py"
)

out = Path(
    "experiments/E14_PublicEdgeValidation"
)

s = src.read_text(encoding="utf-8-sig")

# Preserve original model loading and event selection.
# Sample children across the complete observation period.

s = s.replace(
    "for i, c in enumerate(events):",
    """
import csv

out = Path("experiments/E14_PublicEdgeValidation")
rng = np.random.default_rng(14001)

sample_indices = set(
    rng.choice(
        len(events),
        size=min(10000,len(events)),
        replace=False
    ).tolist()
)

records = []

for i, c in enumerate(events):

    if i not in sample_indices:
        by_src[c.source_host].append(i)
        by_dst[c.destination_host].append(i)
        continue
"""
)

marker = "        nodes = {"

assert marker in s

s = s.replace(
    marker,
    """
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

""" + marker
)

# Stop before node-label evaluation.
marker = "# Ground truth loaded only after reconstruction."

assert marker in s

s = s.split(marker)[0]

s += """
result = pd.DataFrame(records)

result.to_csv(
    out/"e14a_sampled_event_links.csv",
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
    out/"e14a_structural_results.csv",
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
    "scope":"Sampled provenance structural consistency",
    "causal_accuracy_evaluated":False
}

(out/"e14a_audit.json").write_text(
    json.dumps(audit,indent=2)
)

print(summary.to_string(index=False))
print(json.dumps(audit,indent=2))
print("E14-A STRUCTURAL VALIDATION COMPLETE")
"""

(out/"e14a_structural.py").write_text(
    s,encoding="utf-8"
)

print("E14-A script created")

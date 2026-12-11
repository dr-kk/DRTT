import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path("experiments/E6_EvidenceAware")
INPUT = ROOT / "data/pilot/telemetry.csv"
OUTPUT = ROOT / "results/pilot/inferred_actions.csv"

with INPUT.open(newline="", encoding="utf-8-sig") as f:
    events = list(csv.DictReader(f))

events.sort(key=lambda e: (int(e["timestamp"]), e["event_id"]))

groups = []
recent = defaultdict(list)

for event in events:
    t = int(event["timestamp"])
    pair = (event["source_host"], event["destination_host"])

    # Associate only observations on the same directed host pair
    # within a short temporal window.
    candidates = [
        g for g in recent[pair]
        if 0 <= t - g["last_time"] <= 3
        and event["sensor"] not in g["sensors"]
    ]

    if candidates:
        group = min(
            candidates,
            key=lambda g: (t - g["last_time"], g["id"])
        )
    else:
        group = {
            "id": f"IA{len(groups):08d}",
            "last_time": t,
            "sensors": set(),
            "events": []
        }
        groups.append(group)
        recent[pair].append(group)

    group["events"].append(event["event_id"])
    group["sensors"].add(event["sensor"])
    group["last_time"] = t

    recent[pair] = [
        g for g in recent[pair]
        if t - g["last_time"] <= 3
    ]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["inferred_action_id", "event_id"])
    for group in groups:
        for event_id in group["events"]:
            writer.writerow([group["id"], event_id])

print("OBSERVATION ASSOCIATION COMPLETE")
print("Input events:", len(events))
print("Inferred action groups:", len(groups))
print("Multi-observation groups:",
      sum(len(g["events"]) > 1 for g in groups))
print("Output:", OUTPUT)

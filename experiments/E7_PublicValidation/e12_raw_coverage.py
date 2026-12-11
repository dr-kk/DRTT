import csv
import gzip
import uuid
import json
from pathlib import Path
from fastavro import reader

root = Path("ground-truth/darpa/E5-CADETS")
labels = set()

for p in root.glob("*.csv"):
    with p.open(encoding="utf-8-sig") as f:
        labels.update(r[0].strip().lower()
                      for r in csv.reader(f) if r)

raw = Path(r"D:\RnD\DRTT\Ground_Truth\ta1-cadets-1-e5-official-2.bin.116.gz")

def uid(x):
    if isinstance(x, bytes) and len(x) == 16:
        return str(uuid.UUID(bytes=x))
    return str(x).lower() if x else ""

observed = set()
matched = set()
matched_events = 0
total = 0

with gzip.open(raw, "rb") as f:
    for rec in reader(f):
        if rec.get("type") != "RECORD_EVENT":
            continue

        d = rec["datum"]
        total += 1

        nodes = {
            uid(d.get(k))
            for k in ("subject", "predicateObject",
                      "predicateObject2")
        } - {""}

        observed.update(nodes)
        hit = nodes & labels

        if hit:
            matched.update(hit)
            matched_events += 1

        if total % 1000000 == 0:
            print("Processed:", total,
                  "Matched labels:", len(matched),
                  flush=True)

result = {
    "total_events": total,
    "observed_nodes": len(observed),
    "published_labels": len(labels),
    "matched_labels": len(matched),
    "events_touching_labeled_nodes": matched_events,
    "annotation_coverage_pct": 100*len(matched)/len(labels),
    "matched_uuids": sorted(matched)
}

Path("e12_raw_coverage.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8")

print(json.dumps(result, indent=2))

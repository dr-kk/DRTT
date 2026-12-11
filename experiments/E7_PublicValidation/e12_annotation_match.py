import csv
from pathlib import Path

root = Path("ground-truth/darpa/E5-CADETS")

with open("cadets_provenance/provenance_edges.csv",
          encoding="utf-8-sig") as f:
    events = list(csv.DictReader(f))

observed = {
    r[k].strip().lower()
    for r in events
    for k in ("subject_uuid", "object_uuid")
    if r.get(k)
}

all_labels = set()

for p in sorted(root.glob("*.csv")):
    with p.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))

    labels = {r[0].strip().lower() for r in rows if r}
    matched = labels & observed
    all_labels.update(labels)

    print("\nFILE:", p.name)
    print("Annotation rows:", len(rows))
    print("Unique labeled nodes:", len(labels))
    print("Matched nodes:", len(matched))
    print("Unmatched nodes:", len(labels - observed))
    print("Matched UUIDs:", sorted(matched))

print("\nCOMBINED RESULTS")
print("Observed nodes:", len(observed))
print("Unique labeled nodes:", len(all_labels))
print("Matched labeled nodes:", len(all_labels & observed))

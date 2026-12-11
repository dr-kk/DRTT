from pathlib import Path
import zipfile

root = Path("/home/artifacts/graph_construction/CADETS_E5/build_graphs")
bad = []

for day in (8, 9):
    files = sorted(root.glob(f"*/nx/graph_{day}/*"))
    previous_end = None
    gaps = 0

    for p in files:
        try:
            with zipfile.ZipFile(p) as z:
                if z.testzip() is not None:
                    bad.append(str(p))
        except Exception:
            bad.append(str(p))

        start, end = p.name.split("~")
        if previous_end is not None and start != previous_end:
            gaps += 1
        previous_end = end

    print("DAY:", day)
    print("GRAPHS:", len(files))
    print("BOUNDARY GAPS:", gaps)
    print("LAST END:", previous_end)

print("INVALID ARCHIVES:", len(bad))
for p in bad[:10]:
    print(p)

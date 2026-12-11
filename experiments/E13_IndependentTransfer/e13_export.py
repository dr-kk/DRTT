from pathlib import Path
import pandas as pd
import subprocess
import json

root = Path("experiments/E12C_PublicTransfer")
out = Path("experiments/E13_IndependentTransfer")

audit = {}

def parse_timestamp(s):
    date, clock = s.split(" ", 1)
    return pd.Timestamp(
        date + " " + clock.replace("-", ":", 2),
        tz="UTC"
    ).value

for split in ["val", "test"]:

    files = sorted((root / split).rglob("*.csv"))

    windows = []

    for f in files:
        a, b = f.stem.split("~")
        windows.append((
            parse_timestamp(a),
            parse_timestamp(b)
        ))

    windows.sort()

    merged = []

    for a,b in windows:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a,b])

    conditions = " OR ".join(
        f"(timestamp_rec BETWEEN {a} AND {b})"
        for a,b in merged
    )

    sql = f"""
    COPY (
        SELECT
            _id AS event_id,
            timestamp_rec AS timestamp_ns,
            src_index_id AS source_host,
            dst_index_id AS destination_host,
            operation AS event_type
        FROM event_table
        WHERE ({conditions})
          AND src_index_id IS NOT NULL
          AND dst_index_id IS NOT NULL
        ORDER BY timestamp_rec, _id
    ) TO STDOUT WITH CSV HEADER
    """

    target = out / f"{split}_raw.csv"

    print("Exporting:", split, flush=True)

    with target.open("wb") as f:
        subprocess.run(
            [
                "docker", "exec", "-i", "postgres",
                "psql", "-X", "-q",
                "-v", "ON_ERROR_STOP=1",
                "-U", "postgres",
                "-d", "clearscope_e3",
                "-f", "-"
            ],
            input=sql.encode("utf-8"), stdout=f,
            check=True
        )

    count = sum(
        len(chunk)
        for chunk in pd.read_csv(
            target,
            chunksize=250000
        )
    )

    audit[split] = {
        "windows": len(windows),
        "merged_windows": len(merged),
        "raw_events": count,
        "start_ns": min(a for a,b in windows),
        "end_ns": max(b for a,b in windows),
        "file_size_MB": target.stat().st_size/1e6
    }

    print(audit[split], flush=True)

(out / "e13_export_audit.json").write_text(
    json.dumps(audit, indent=2)
)

print("E13 RAW EXPORT COMPLETE")


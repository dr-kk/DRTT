from pathlib import Path
import pandas as pd
import numpy as np
import subprocess
import json

root = Path("experiments/E12C_PublicTransfer")
out = Path("experiments/E13_IndependentTransfer")

audit = {}

# Use actual event timestamps, not filename timestamps.
for split in ["val", "test"]:

    windows = []

    for f in sorted((root / split).rglob("*.csv")):
        t = pd.read_csv(f, usecols=["time"])["time"]

        if len(t):
            windows.append((int(t.min()), int(t.max())))

    windows.sort()
    merged = []

    for a,b in windows:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a,b])

    values = ",".join(
        f"({a}::bigint,{b}::bigint)"
        for a,b in merged
    )

    sql = f"""
    COPY (
        SELECT
            e._id AS event_id,
            e.timestamp_rec AS timestamp_ns,
            e.src_index_id AS source_host,
            e.dst_index_id AS destination_host,
            e.operation AS event_type
        FROM event_table e
        JOIN (VALUES {values}) AS w(a,b)
          ON e.timestamp_rec BETWEEN w.a AND w.b
        WHERE e.src_index_id IS NOT NULL
          AND e.dst_index_id IS NOT NULL
        ORDER BY e.timestamp_rec,e._id
    ) TO STDOUT WITH CSV HEADER;
    """

    print("Exporting corrected", split, flush=True)

    with (out / f"{split}_raw.csv").open("wb") as f:
        subprocess.run(
            [
                "docker","exec","-i","postgres",
                "psql","-X","-q",
                "-v","ON_ERROR_STOP=1",
                "-U","postgres",
                "-d","clearscope_e3",
                "-f","-"
            ],
            input=sql.encode("utf-8"),
            stdout=f,
            check=True
        )

    audit[split] = {
        "windows": len(windows),
        "merged_windows": len(merged),
        "start_ns": min(a for a,b in windows),
        "end_ns": max(b for a,b in windows)
    }

# Independent statistical anomaly model.
def load(split):
    df = pd.read_csv(
        out / f"{split}_raw.csv",
        dtype={
            "source_host": str,
            "destination_host": str,
            "event_type": str
        }
    )

    df = df.dropna().reset_index(drop=True)

    df["pair"] = (
        df.source_host + "|" + df.destination_host
    )

    return df

val = load("val")
test = load("test")

assert len(val) > 0
assert len(test) > 0
assert val.timestamp_ns.max() < test.timestamp_ns.min()

features = [
    "event_type",
    "source_host",
    "destination_host",
    "pair"
]

counts = {
    col: val[col].value_counts()
    for col in features
}

def rarity(df):
    result = np.zeros(len(df), dtype=float)

    for col in features:
        c = df[col].map(counts[col]).fillna(0)

        probability = (
            (c + 1) /
            (len(val) + len(counts[col]) + 1)
        )

        result += -np.log(probability.to_numpy())

    return result / len(features)

reference = np.sort(rarity(val))

for split, df in [("val",val),("test",test)]:

    raw_score = rarity(df)

    signal = np.searchsorted(
        reference,
        raw_score,
        side="right"
    ) / len(reference)

    adapted = pd.DataFrame({
        "event_id": df.event_id.astype(str),
        "timestamp": (
            df.timestamp_ns - df.timestamp_ns.min()
        ) // 1000000000,
        "source_host": df.source_host,
        "destination_host": df.destination_host,
        "sensor": "PROVENANCE",
        "event_type": df.event_type,
        "signal": signal
    })

    adapted.to_csv(
        out / f"{split}_adapted.csv",
        index=False
    )

    audit[split].update({
        "events": len(adapted),
        "signal_ge_065": int((signal >= 0.65).sum()),
        "signal_percentiles": np.percentile(
            signal,[0,25,50,75,95,100]
        ).tolist(),
        "saturated_signals": int((signal == 1).sum())
    })

    print(split.upper(),audit[split],flush=True)

audit["method"] = "Validation-fitted statistical rarity"
audit["orthrus_anomaly_scores_used"] = False
audit["malicious_labels_used"] = False
audit["sensor"] = "Constant placeholder"
audit["timestamp_unit"] = "Seconds"

(out / "e13_adapter_audit.json").write_text(
    json.dumps(audit,indent=2)
)

print("E13 INDEPENDENT ADAPTER COMPLETE")

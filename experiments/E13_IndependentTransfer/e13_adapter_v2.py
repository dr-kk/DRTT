from pathlib import Path
import pandas as pd
import numpy as np
import json

root = Path("experiments/E13_IndependentTransfer")

def load(split):
    df = pd.read_csv(
        root / f"{split}_raw.csv",
        dtype={
            "source_host": str,
            "destination_host": str,
            "event_type": str
        }
    ).dropna()

    df = df.sort_values(
        ["timestamp_ns","event_id"]
    ).reset_index(drop=True)

    df["self_loop"] = (
        df.source_host == df.destination_host
    ).astype(int)

    df["src_gap"] = (
        df.groupby("source_host")["timestamp_ns"]
        .diff().div(1e9)
        .fillna(90).clip(0,90)
    )

    df["dst_gap"] = (
        df.groupby("destination_host")["timestamp_ns"]
        .diff().div(1e9)
        .fillna(90).clip(0,90)
    )

    return df

val = load("val")
test = load("test")

counts = val.event_type.value_counts()

def features(df):
    c = df.event_type.map(counts).fillna(0)

    rarity = -np.log(
        (c.to_numpy()+1) /
        (len(val)+len(counts)+1)
    )

    return np.column_stack([
        rarity,
        np.log1p(df.src_gap.to_numpy()),
        np.log1p(df.dst_gap.to_numpy()),
        df.self_loop.to_numpy()
    ])

V = features(val)

center = np.median(V,axis=0)

scale = np.maximum(
    np.percentile(V,75,axis=0) -
    np.percentile(V,25,axis=0),
    0.1
)

def score(df):
    X = features(df)

    z = np.abs((X-center)/scale)

    raw = np.log1p(z).mean(axis=1)

    return raw

reference = score(val)

calibration = max(
    float(np.percentile(reference,65)),
    0.01
)

audit = {}

for split,df in [("val",val),("test",test)]:

    raw = score(df)

    # Continuous mapping without empirical-CDF clipping.
    signal = raw / (
        raw + calibration*(0.35/0.65)
    )

    adapted = pd.DataFrame({
        "event_id": df.event_id.astype(str),
        "timestamp": (
            df.timestamp_ns-df.timestamp_ns.min()
        ) // 1000000000,
        "source_host": df.source_host,
        "destination_host": df.destination_host,
        "sensor": "PROVENANCE",
        "event_type": df.event_type,
        "signal": signal
    })

    adapted.to_csv(
        root / f"{split}_adapted_v2.csv",
        index=False
    )

    audit[split] = {
        "events": len(adapted),
        "signal_ge_065": int((signal>=0.65).sum()),
        "signal_percentiles": np.percentile(
            signal,[0,25,50,75,95,100]
        ).tolist(),
        "saturated": int((signal==1).sum())
    }

    print(split.upper(),audit[split],flush=True)

audit["orthrus_scores_used"] = False
audit["malicious_labels_used"] = False
audit["calibration"] = calibration
audit["features"] = [
    "operation rarity",
    "source interarrival time",
    "destination interarrival time",
    "self loop"
]

(root / "e13_adapter_v2_audit.json").write_text(
    json.dumps(audit,indent=2)
)

print("E13 ADAPTER V2 COMPLETE")

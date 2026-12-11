from pathlib import Path
import pandas as pd
import numpy as np
import json

root = Path("experiments/E12C_PublicTransfer")

def load_split(split):
    files = sorted((root / split).rglob("*.csv"))
    cols = ["loss", "srcnode", "dstnode", "edge_type", "time"]
    df = pd.concat(
        [pd.read_csv(f, usecols=cols) for f in files],
        ignore_index=True
    )
    df = df.dropna(subset=cols)
    df = df[np.isfinite(df["loss"])].copy()
    df["time"] = df["time"].astype("int64")
    return df.sort_values("time", kind="stable").reset_index(drop=True)

val = load_split("val")
test = load_split("test")

reference = np.sort(val["loss"].to_numpy())

assert len(reference) > 0

def adapt(df):
    signal = np.searchsorted(
        reference,
        df["loss"].to_numpy(),
        side="right"
    ) / len(reference)

    return pd.DataFrame({
        "event_id": ["E" + str(i) for i in range(len(df))],
        "timestamp": (df["time"] - df["time"].min()) // 1000000000,
        "source_host": df["srcnode"].astype(str),
        "destination_host": df["dstnode"].astype(str),
        "sensor": "PROVENANCE",
        "event_type": df["edge_type"],
        "signal": signal
    })

for name, df in [("val", val), ("test", test)]:
    adapted = adapt(df)

    adapted.to_csv(
        root / f"{name}_adapted.csv",
        index=False
    )

    print(name.upper())
    print("Events:", len(adapted))
    print("Signal >= 0.65:", (adapted.signal >= 0.65).sum())
    print("Signal percentiles:",
          np.percentile(adapted.signal, [0,25,50,75,95,100]))
    print("Unique source entities:", adapted.source_host.nunique())
    print("Unique destination entities:", adapted.destination_host.nunique())

audit = {
    "dataset": "CLEARSCOPE_E3",
    "validation_events": len(val),
    "test_events": len(test),
    "normalization": "Validation empirical CDF",
    "timestamp_unit": "seconds",
    "window": 90,
    "sensor": "constant placeholder",
    "entity_mapping": "provenance node IDs",
    "test_labels_used": False,
    "scope": "Exploratory retrospective component transfer"
}

(root / "adapter_audit.json").write_text(
    json.dumps(audit, indent=2)
)

print("E12-C ADAPTER COMPLETE")

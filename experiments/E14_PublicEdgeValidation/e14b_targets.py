import pandas as pd
from pathlib import Path

out = Path("experiments/E14_PublicEdgeValidation")

df = pd.read_csv(
    "experiments/E13_IndependentTransfer/test_raw.csv",
    dtype={
        "source_host":str,
        "destination_host":str
    }
)

ids = {"316418", "318424", "362801"}

mask = (
    df.source_host.isin(ids) |
    df.destination_host.isin(ids)
)

target = df[mask].copy()

target["time_utc"] = pd.to_datetime(
    target.timestamp_ns,
    unit="ns",
    utc=True
)

target = target.sort_values("timestamp_ns")

print("Total test events:",len(df))
print("Report-associated test events:",len(target))

print(target.to_string(index=False))

target.to_csv(
    out/"e14b_target_events.csv",
    index=False
)

target[["event_id"]].to_csv(
    out/"e14b_target_ids.csv",
    index=False
)

print("E14-B TARGET IDENTIFICATION COMPLETE")

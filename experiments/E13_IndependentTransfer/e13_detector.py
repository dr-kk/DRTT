from pathlib import Path
import sys
import pickle
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path("experiments/E13_IndependentTransfer")
base = Path("experiments/E5_ClosedLoop")

sys.path.insert(0, str((base / "src/causal").resolve()))

import e5c38_end_to_end as original

train = base / "data/causal/e5c15_train"

tr = original.read(train / "telemetry.csv")

ty = {
    r["event_id"]: int(r["malicious"])
    for r in original.read(train / "ground_truth.csv")
}

tx = original.extract(tr,90)

X = np.asarray([
    tx[r["event_id"]] for r in tr
])

y = np.asarray([
    ty[r["event_id"]] for r in tr
])

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        class_weight=None,
        random_state=0
    )
)

model.fit(X,y)

with (root / "original_detector.pkl").open("wb") as f:
    pickle.dump(model,f)

print("Original detector reconstructed",flush=True)
print("Training events:",len(X),flush=True)

df = pd.read_csv(
    root / "test_adapted_v2.csv",
    dtype={
        "event_id":str,
        "source_host":str,
        "destination_host":str
    }
)

df = df.sort_values(
    ["timestamp","event_id"]
).reset_index(drop=True)

# Count prior events in [t-90,t), excluding
# all events sharing the current timestamp.
def rolling_count(frame, keys):

    counts = np.zeros(len(frame),dtype=np.int32)

    timestamps = frame.timestamp.to_numpy(
        dtype=np.int64
    )

    groups = frame.groupby(
        keys,sort=False
    ).indices

    for idx in groups.values():

        t = timestamps[idx]

        left = np.searchsorted(
            t,t-90,side="left"
        )

        right = np.searchsorted(
            t,t,side="left"
        )

        counts[idx] = right-left

    return counts

print("Extracting source activity",flush=True)

src = rolling_count(df,"source_host")

print("Extracting destination activity",flush=True)

dst = rolling_count(df,"destination_host")

print("Extracting pair activity",flush=True)

pair = rolling_count(
    df,["source_host","destination_host"]
)

features = np.column_stack([
    df.signal.to_numpy(),
    src,
    dst,
    pair
])

# Verify optimized features against original
# extraction on a small chronological prefix.
sample = df.head(5000).to_dict("records")

reference = original.extract(sample,90)

expected = np.asarray([
    reference[r["event_id"]] for r in sample
])

np.testing.assert_allclose(
    features[:len(sample)],
    expected
)

print("Original feature equivalence: PASS",flush=True)

probs = model.predict_proba(features)[:,1]

df["detector_probability"] = probs

n = len(df)

budget = min(
    n,
    round(1.5 * int((df.signal>=0.65).sum()))
)

selected = df.sort_values(
    ["detector_probability","event_id"],
    ascending=[False,True]
).head(budget)

selected = selected.sort_values(
    ["timestamp","event_id"]
)

selected.to_csv(
    root / "e13_detector_selected.csv",
    index=False
)

audit = {
    "training_events":len(X),
    "test_events":n,
    "alert_budget":budget,
    "selected_events":len(selected),
    "selection_fraction":len(selected)/n,
    "detector_probability_percentiles":
        np.percentile(
            probs,[0,25,50,75,95,100]
        ).tolist(),
    "feature_equivalence_check":"PASS",
    "public_label_training":False,
    "orthrus_scores_used":False,
    "training_telemetry_sha256":
        hashlib.sha256(
            (train/"telemetry.csv").read_bytes()
        ).hexdigest()
}

(root / "e13_detector_audit.json").write_text(
    json.dumps(audit,indent=2)
)

print(json.dumps(audit,indent=2))
print("E13 ORIGINAL DETECTOR COMPLETE")

import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("experiments")
E5 = ROOT / "E5_ClosedLoop"
E6 = ROOT / "E6_EvidenceAware"
CAUSAL = E5 / "src" / "causal"
MODELS = E5 / "results" / "causal"
INPUT = E6 / "data" / "pilot" / "telemetry.csv"
OUTPUT = E6 / "results" / "pilot"

sys.path.insert(0, str(CAUSAL.resolve()))

import e5c15_reranker as base
import e5c38_end_to_end as c38
import e5c58_compatible_gate_calibration as c58

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    with path.open("rb") as f:
        return pickle.load(f)

def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def main():
    old_path = MODELS / "e5c15" / "reranker.pkl"
    ranker_path = MODELS / "e5c56" / "reranker_no_gap_rank.pkl"
    gate_path = MODELS / "e5c58" / "compatible_gate.pkl"

    ranker = load(ranker_path)
    gate = load(gate_path)

    assert ranker["features"] == base.FEATURES[:-1]
    assert gate["features"] == c58.GATE_FEATURES
    assert ranker["model"].n_features_in_ == 10
    assert gate["model"].n_features_in_ == 14
    assert ranker["baseline_sha256"] == sha(old_path)
    assert gate["e5c56_sha256"] == sha(ranker_path)
    assert gate["baseline_e5c15_sha256"] == sha(old_path)
    assert abs(float(gate["budget"]) - 1.5) < 1e-9

    # Original E5 detector training data: never E6 truth.
    train_path = E5 / "data" / "causal" / "e5c15_train"
    if not (train_path / "telemetry.csv").exists():
        raise FileNotFoundError(
            "E5 training directory not found: " + str(train_path)
            + ". Check C69 --train argument."
        )

    train = c58.read(train_path / "telemetry.csv")
    truth = c58.read(train_path / "ground_truth.csv")
    labels = {
        r["event_id"]: int(r["malicious"]) for r in truth
    }
    ids = [r["event_id"] for r in train]
    features = c38.extract(train, 90)

    detector = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight=None,
            random_state=0
        )
    )
    detector.fit(
        np.asarray([features[i] for i in ids]),
        np.asarray([labels[i] for i in ids])
    )

    events = read(INPUT)
    assert set(events[0]) == base.SCHEMA
    for e in events:
        e["timestamp"] = int(e["timestamp"])
        e["signal"] = float(e["signal"])

    event_ids = [e["event_id"] for e in events]
    ef = c38.extract(events, 90)
    probabilities = detector.predict_proba(
        np.asarray([ef[i] for i in event_ids])
    )[:, 1]

    budget = min(
        len(events),
        int(round(
            sum(float(e["signal"]) >= 0.65 for e in events) * 1.5
        ))
    )

    chosen = {
        i for i, _ in sorted(
            zip(event_ids, probabilities),
            key=lambda z: (-float(z[1]), z[0])
        )[:budget]
    }

    rows = c58.top_rows(events, chosen, ranker, 90)
    if not rows:
        raise RuntimeError("No reconstruction candidates")

    gate_probs = gate["model"].predict_proba(
        np.asarray([r["features"] for r in rows])
    )[:, 1]

    predictions = []
    for row, probability in zip(rows, gate_probs):
        count = int(round(np.expm1(row["features"][4])))
        cutoff = 0.800 if count >= 16 else 0.725
        predictions.append({
            "parent_event_id": row["parent"],
            "child_event_id": row["child"],
            "gate_probability": float(probability),
            "candidate_count": count,
            "cutoff": cutoff,
            "accepted": int(float(probability) >= cutoff)
        })

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(predictions[0])
        )
        writer.writeheader()
        writer.writerows(predictions)

    report = {
        "experiment": "E6-Frozen-E5-Inference",
        "events": len(events),
        "alert_budget": budget,
        "candidate_children": len(rows),
        "accepted_edges": sum(r["accepted"] for r in predictions),
        "reranker_sha256": sha(ranker_path),
        "gate_sha256": sha(gate_path),
        "sparse_cutoff": 0.725,
        "dense_cutoff": 0.800,
        "density_boundary": 16,
        "e6_ground_truth_used_for_inference": False
    }

    (OUTPUT / "inference_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()




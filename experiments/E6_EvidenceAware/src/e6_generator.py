import argparse
import csv
import json
import random
from pathlib import Path

HOSTS = [f"host{i:02d}" for i in range(1, 21)]

STAGES = [
    ("reconnaissance", "network", "connection"),
    ("initial_access", "authentication", "login"),
    ("execution", "endpoint", "process_start"),
    ("privilege_escalation", "endpoint", "configuration_change"),
    ("credential_access", "authentication", "login"),
    ("lateral_movement", "network", "connection"),
    ("objective", "application", "file_access"),
]

CORROBORATION = {
    "network": ("endpoint", "connection"),
    "authentication": ("network", "connection"),
    "endpoint": ("application", "service_request"),
    "application": ("endpoint", "file_access"),
}

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def generate(seed, campaigns, background, missing_rate, conflict_rate):
    rng = random.Random(seed)
    raw = []
    action_truth = []
    counter = 0

    def add_observation(action, t, src, dst, sensor, etype, signal):
        nonlocal counter
        internal = f"obs_{counter}"
        counter += 1
        raw.append({
            "internal": internal,
            "action": action,
            "timestamp": t,
            "source_host": src,
            "destination_host": dst,
            "sensor": sensor,
            "event_type": etype,
            "signal": round(max(0, min(1, signal)), 5),
        })
        return internal

    for campaign in range(campaigns):
        hosts = rng.sample(HOSTS, 5)
        t = rng.randint(100, 1000)
        previous_action = ""

        for index, (stage, sensor, etype) in enumerate(STAGES, 1):
            t += rng.randint(12, 25)

            if index <= 2:
                src, dst = hosts[0], hosts[1]
            elif index <= 4:
                src, dst = hosts[1], hosts[2]
            elif index <= 6:
                src, dst = hosts[2], hosts[3]
            else:
                src, dst = hosts[3], hosts[4]

            action = f"attack_{campaign}_{index}"
            primary = add_observation(
                action, t, src, dst, sensor, etype,
                rng.gauss(0.68, 0.22)
            )

            observations = [primary]
            secondary_sensor, secondary_type = CORROBORATION[sensor]

            if rng.random() >= missing_rate:
                conflicting = rng.random() < conflict_rate

                obs = add_observation(
                    action,
                    t + rng.randint(1, 3),
                    rng.choice(HOSTS) if conflicting else src,
                    rng.choice(HOSTS) if conflicting else dst,
                    secondary_sensor,
                    secondary_type,
                    rng.gauss(0.47 if conflicting else 0.65, 0.20),
                )
                observations.append(obs)

            action_truth.append({
                "action": action,
                "campaign": campaign,
                "stage": stage,
                "predecessor_action": previous_action,
                "primary": primary,
                "observations": observations,
                "malicious": 1,
            })
            previous_action = action

    for index in range(background):
        t = rng.randint(0, 1500)
        src, dst = rng.sample(HOSTS, 2)
        sensor, etype = rng.choice(STAGES)[1:]
        action = f"benign_{index}"

        primary = add_observation(
            action, t, src, dst, sensor, etype,
            rng.gauss(0.47, 0.22)
        )
        observations = [primary]

        if rng.random() >= missing_rate:
            secondary_sensor, secondary_type = CORROBORATION[sensor]
            observations.append(add_observation(
                action, t + rng.randint(1, 3), src, dst,
                secondary_sensor, secondary_type,
                rng.gauss(0.47, 0.22)
            ))

        action_truth.append({
            "action": action,
            "campaign": "",
            "stage": "benign",
            "predecessor_action": "",
            "primary": primary,
            "observations": observations,
            "malicious": 0,
        })

    raw.sort(key=lambda r: (r["timestamp"], r["internal"]))
    idmap = {r["internal"]: f"EV{i:08d}" for i, r in enumerate(raw)}

    telemetry = []
    for r in raw:
        telemetry.append({
            k: idmap[r["internal"]] if k == "event_id" else r[k]
            for k in []
        } | {
            "event_id": idmap[r["internal"]],
            "timestamp": r["timestamp"],
            "source_host": r["source_host"],
            "destination_host": r["destination_host"],
            "sensor": r["sensor"],
            "event_type": r["event_type"],
            "signal": r["signal"],
        })

    truth = []
    for a in action_truth:
        for obs in a["observations"]:
            truth.append({
                "event_id": idmap[obs],
                "action_id": a["action"],
                "campaign_id": a["campaign"],
                "malicious": a["malicious"],
                "stage": a["stage"],
                "predecessor_action_id": a["predecessor_action"],
                "primary_event_id": idmap[a["primary"]],
            })

    assert len(telemetry) == len(truth)
    assert not (
        {"malicious", "campaign_id", "stage", "action_id"}
        & set(telemetry[0])
    )

    return telemetry, truth

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--campaigns", type=int, default=100)
    parser.add_argument("--background", type=int, default=10000)
    parser.add_argument("--missing-rate", type=float, default=0.20)
    parser.add_argument("--conflict-rate", type=float, default=0.10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not 0 <= args.missing_rate <= 1:
        parser.error("Invalid missing rate")
    if not 0 <= args.conflict_rate <= 1:
        parser.error("Invalid conflict rate")
    if args.campaigns < 1 or args.background < 0:
        parser.error("Invalid campaign/background count")

    events, truth = generate(
        args.seed, args.campaigns, args.background,
        args.missing_rate, args.conflict_rate
    )

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "telemetry.csv", events)
    write_csv(args.output / "ground_truth.csv", truth)

    report = {
        "experiment": "E6-EvidenceAware",
        "seed": args.seed,
        "campaigns": args.campaigns,
        "observations": len(events),
        "malicious_observations": sum(
            r["malicious"] for r in truth
        ),
        "benign_observations": sum(
            not r["malicious"] for r in truth
        ),
        "missing_rate": args.missing_rate,
        "conflict_rate": args.conflict_rate,
        "status": "GENERATED",
    }

    (args.output / "audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

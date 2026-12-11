import os
import sys
import time
import csv
import gc
import random
import torch
import wandb
import numpy as np

sys.path.insert(0, "/home/src")

from config import *
from provnet_utils import *
from attack_reconstruction.tracing_methods import depimpact
import labelling

from collections import defaultdict

def targeted_ground_truth(cfg):
    records = []

    for file in cfg.dataset.ground_truth_relative_path:
        with open(os.path.join(cfg._ground_truth_dir, file)) as f:
            records.extend(list(csv.reader(f)))

    uuids = sorted({row[0] for row in records})
    cur, conn = labelling.init_database_connection(cfg)

    mapping = {}

    try:
        for table in [
            "file_node_table",
            "netflow_node_table",
            "subject_node_table"
        ]:
            cur.execute(
                f"SELECT index_id, node_uuid FROM {table} "
                "WHERE node_uuid = ANY(%s)",
                (uuids,)
            )

            seen = {}

            for nid, uuid in cur.fetchall():
                if uuid in seen and seen[uuid] != nid:
                    raise RuntimeError(
                        f"Ambiguous UUID mapping: {uuid}"
                    )
                seen[uuid] = nid

            mapping.update(seen)
    finally:
        cur.close()
        conn.close()

    assert set(uuids) == set(mapping)

    ids, paths, uuid_to_id = set(), {}, {}

    for row in records:
        nid = int(mapping[row[0]])
        ids.add(nid)
        paths[nid] = row[1]
        uuid_to_id[row[0]] = str(nid)

    return ids, paths, uuid_to_id


args, unknown = get_runtime_required_args(
    return_unknown_args=True
)

wandb.init(
    project="orthrus_repo",
    name="E12A_FINAL_TRACING",
    mode="disabled"
)

cfg = get_yml_cfg(args)

if cfg.detection.gnn_training.use_seed:
    seed = cfg._seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

assert cfg.dataset.name == "CADETS_E5"
assert cfg.detection.evaluation.used_method.strip() == "node_evaluation"
assert cfg.attack_reconstruction.tracing.used_method == "depimpact"

start = time.time()

in_dir = cfg.detection.evaluation.node_evaluation._precision_recall_dir

results = torch.load(
    os.path.join(in_dir, "result_model_epoch_1.pth"),
    map_location="cpu"
)

before = torch.load(
    os.path.join(in_dir, "stats_model_epoch_1.pth"),
    map_location="cpu"
)

positive_nodes = {
    int(nid)
    for nid, data in results.items()
    if int(data["y_hat"]) == 1
}

assert len(results) == 3134264
assert len(positive_nodes) == 7

print("E12A EVALUATED NODES:", len(results), flush=True)
print("E12A POSITIVE NODES:", len(positive_nodes), flush=True)

ground_truth, _, _ = targeted_ground_truth(cfg)

base_dir = cfg.graph_construction.build_graphs._graphs_dir

test_dir = os.path.join(
    cfg.edge_featurization.embed_edges._edge_embeds_dir,
    "test"
)

files = sorted(os.listdir(test_dir))
assert len(files) == 2417

used_method = cfg.attack_reconstruction.tracing.depimpact.used_method
score_method = cfg.attack_reconstruction.tracing.depimpact.score_method

tw_to_info = {}
detailed_info = []
all_traced_nodes = set()
evaluated_seen = set()
task_count = 0

for tw, filename in enumerate(files):

    timestr = filename[:-20]
    day = timestr[8:10].lstrip("0")

    graph_path = os.path.join(
        base_dir, f"graph_{day}/{timestr}"
    )

    graph = torch.load(graph_path, map_location="cpu")

    pois = []

    for node in graph.nodes():
        nid = int(node)

        if nid in results:
            evaluated_seen.add(nid)

            if nid in positive_nodes:
                pois.append(nid)

    if pois:
        node_scores = {
            str(int(n)): results[int(n)]["score"]
            for n in graph.nodes()
            if int(n) in results
        }

        tasks = [
            (
                tw,
                graph_path,
                poi,
                node_scores,
                used_method,
                score_method
            )
            for poi in pois
        ]

        del graph

        print(
            f"E12A TRACING TW {tw}: {len(pois)} POIs",
            flush=True
        )

        traced = depimpact.worker_func(tasks, 0)

        task_count += len(tasks)

        for tw_id, path, nodes, poi, elapsed in traced:

            nodes = set(nodes)

            tps = sum(
                int(n) in ground_truth for n in nodes
            )

            fps = len(nodes) - tps

            detailed_info.append((
                int(poi),
                tw_id,
                "TP" if poi in ground_truth else "FP",
                tps,
                fps,
                f"{elapsed:.2f}"
            ))

            if tw_id not in tw_to_info:
                tw_to_info[tw_id] = {
                    "graph_dir": path,
                    "subgraph_nodes": set()
                }

            tw_to_info[tw_id]["subgraph_nodes"].update(nodes)

            all_traced_nodes.update(
                int(n) for n in nodes
            )

        del node_scores, tasks, traced

    else:
        del graph

    if (tw + 1) % 100 == 0:
        gc.collect()

        print(
            f"E12A GRAPH SCAN: {tw+1}/{len(files)}",
            "tasks:", task_count,
            flush=True
        )

assert task_count > 0

print("E12A GRAPH SCAN COMPLETE", flush=True)
print("E12A TRACING TASKS:", task_count, flush=True)
print("E12A UNIQUE TRACED NODES:", len(all_traced_nodes), flush=True)

# Match the original tracing metric universe:
# evaluated nodes actually present in test graphs.

assert evaluated_seen == set(results), (
    "Tracing and evaluation node universes differ"
)

truth = []
predictions = []
scores = []

for nid, data in results.items():
    truth.append(int(data["y_true"]))
    predictions.append(int(int(nid) in all_traced_nodes))
    scores.append(data["score"])

after = classifier_evaluation(
    truth, predictions, scores
)

out_dir = cfg.attack_reconstruction.tracing._tracing_graph_dir
os.makedirs(out_dir, exist_ok=True)

depimpact.save_detailed_infos(
    detailed_info,
    os.path.join(
        out_dir,
        used_method + "_" + score_method + "_detailed.csv"
    )
)

torch.save(
    tw_to_info,
    os.path.join(out_dir, "results.pth")
)

torch.save(
    after,
    os.path.join(out_dir, "e12a_final_tracing_stats.pth")
)

print("=" * 70)
print("BEFORE ATTACK RECONSTRUCTION")

for k, v in before.items():
    print(f"{k}: {v}")

print("=" * 70)
print("AFTER ATTACK RECONSTRUCTION")

for k, v in after.items():
    print(f"{k}: {v}")

print("=" * 70)
print("Tracing seconds:", time.time() - start)
print("E12A FINAL TRACING COMPLETE")

wandb.finish()

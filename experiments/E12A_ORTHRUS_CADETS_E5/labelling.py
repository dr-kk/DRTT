from collections import defaultdict

from config import *
from provnet_utils import *

def get_ground_truth(cfg):
    cur, connect = init_database_connection(cfg)
    uuid2nids, _ = get_uuid2nids(cur)

    ground_truth_nids, ground_truth_paths = [], {}
    uuid_to_node_id = {}
    for file in cfg.dataset.ground_truth_relative_path:
        with open(os.path.join(cfg._ground_truth_dir, file), 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                node_uuid, node_labels, _ = row[0], row[1], row[2]
                node_id = uuid2nids[node_uuid]
                ground_truth_nids.append(int(node_id))
                ground_truth_paths[int(node_id)] = node_labels
                uuid_to_node_id[node_uuid] = str(node_id)
    return set(ground_truth_nids), ground_truth_paths, uuid_to_node_id

def get_GP_of_each_attack(cfg):
    cur, connect = init_database_connection(cfg)
    uuid2nids, _ = get_uuid2nids(cur)

    attack_to_nids = {}

    for i, file in enumerate(cfg.dataset.ground_truth_relative_path):
        attack_to_nids[i] = set()
        with open(os.path.join(cfg._ground_truth_dir, file), 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                node_uuid, node_labels, _ = row[0], row[1], row[2]
                node_id = uuid2nids[node_uuid]
                attack_to_nids[i].add(int(node_id))
    return attack_to_nids


def get_uuid2nids(cur):
    queries = {
        "file": "SELECT index_id, node_uuid FROM file_node_table;",
        "netflow": "SELECT index_id, node_uuid FROM netflow_node_table;",
        "subject": "SELECT index_id, node_uuid FROM subject_node_table;"
    }
    uuid2nids = {}
    nid2uuid = {}
    for node_type, query in queries.items():
        cur.execute(query)
        rows = cur.fetchall()
        for row in rows:
            uuid2nids[row[1]] = row[0]
            nid2uuid[row[0]] = row[1]

    return uuid2nids, nid2uuid

def datetime_to_ns_time_US(date):
    """
    :param date: str   format: %Y-%m-%d %H:%M:%S   e.g. 2013-10-10 23:40:00
    :return: nano timestamp
    """
    tz = pytz.timezone('US/Eastern')
    timeArray = time.strptime(date, "%Y-%m-%d %H:%M:%S")
    dt = datetime.fromtimestamp(mktime(timeArray))
    timestamp = tz.localize(dt)
    timestamp = timestamp.timestamp()
    timeStamp = timestamp * 1000000000
    return int(timeStamp)

def get_events(cur,
               start_time,
               end_time,):
    # malicious_nodes_str = ', '.join(f"'{node}'" for node in malicious_nodes)
    # sql = f"SELECT * FROM event_table WHERE timestamp_rec BETWEEN '{start_time}' AND '{end_time}' AND src_index_id IN ({malicious_nodes_str});"
    sql = f"SELECT * FROM event_table WHERE timestamp_rec BETWEEN '{start_time}' AND '{end_time}';"

    cur.execute(sql)
    rows = cur.fetchall()
    return rows

def get_t2malicious_node_original(cfg) -> dict[list]:
    cur, connect = init_database_connection(cfg)
    uuid2nids, nid2uuid = get_uuid2nids(cur)

    t_to_node = defaultdict(list)

    for attack_tuple in cfg.dataset.attack_to_time_window:
        attack = attack_tuple[0]
        start_time = datetime_to_ns_time_US(attack_tuple[1])
        end_time = datetime_to_ns_time_US(attack_tuple[2])

        ground_truth_nids = []
        with open(os.path.join(cfg._ground_truth_dir, attack), 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                node_uuid, node_labels, _ = row[0], row[1], row[2]
                node_id = uuid2nids[node_uuid]
                ground_truth_nids.append(str(node_id))

            rows = get_events(cur, start_time, end_time)
            for row in rows:
                src_id = row[1]
                dst_id = row[4]
                t = row[6]
                if src_id in ground_truth_nids:
                    t_to_node[int(t)].append(nid2uuid[int(src_id)])
                if dst_id in ground_truth_nids:
                    t_to_node[int(t)].append(nid2uuid[int(dst_id)])

    return t_to_node


def get_t2malicious_node(cfg):
    if cfg.dataset.name != "CADETS_E5":
        return get_t2malicious_node_original(cfg)

    cur, connect = init_database_connection(cfg)
    t_to_node = defaultdict(list)

    try:
        attacks = list(cfg.dataset.attack_to_time_window)
        attack_uuids = {}
        all_uuids = set()

        for attack_tuple in attacks:
            attack = attack_tuple[0]

            with open(
                os.path.join(cfg._ground_truth_dir, attack),
                "r"
            ) as f:
                uuids = [row[0] for row in csv.reader(f)]

            attack_uuids[attack] = uuids
            all_uuids.update(uuids)

        uuid2nids = {}
        nid2uuid = {}

        for table in [
            "file_node_table",
            "netflow_node_table",
            "subject_node_table"
        ]:
            cur.execute(
                f"SELECT index_id, node_uuid FROM {table} "
                "WHERE node_uuid = ANY(%s)",
                (sorted(all_uuids),)
            )

            for nid, uuid in cur.fetchall():
                uuid2nids[uuid] = nid
                nid2uuid[int(nid)] = uuid

        missing = all_uuids - set(uuid2nids)

        if missing:
            raise RuntimeError(
                f"Missing ground-truth UUIDs: {len(missing)}"
            )

        print(
            "E12 LABELS: Ground-truth UUIDs mapped:",
            len(uuid2nids),
            flush=True
        )

        for i, attack_tuple in enumerate(attacks):
            attack = attack_tuple[0]
            start_time = datetime_to_ns_time_US(attack_tuple[1])
            end_time = datetime_to_ns_time_US(attack_tuple[2])

            ids = {
                str(uuid2nids[u])
                for u in attack_uuids[attack]
            }

            print(
                f"E12 LABELS: Attack {i+1}/{len(attacks)}",
                attack,
                "nodes:", len(ids),
                flush=True
            )

            count = 0

            with connect.cursor(
                name=f"e12_labels_{i}"
            ) as stream:

                stream.itersize = 8192

                stream.execute(
                    """
                    SELECT src_index_id,
                           dst_index_id,
                           timestamp_rec
                    FROM event_table
                    WHERE timestamp_rec BETWEEN %s AND %s
                    AND (
                        src_index_id = ANY(%s)
                        OR dst_index_id = ANY(%s)
                    )
                    """,
                    (
                        start_time,
                        end_time,
                        sorted(ids),
                        sorted(ids)
                    )
                )

                for src_id, dst_id, t in stream:
                    if src_id in ids:
                        t_to_node[int(t)].append(
                            nid2uuid[int(src_id)]
                        )

                    if dst_id in ids:
                        t_to_node[int(t)].append(
                            nid2uuid[int(dst_id)]
                        )

                    count += 1

            print(
                "E12 LABELS: Matched events:",
                count,
                flush=True
            )

        print(
            "E12 LABELS: Complete. Timestamps:",
            len(t_to_node),
            flush=True
        )

        return t_to_node

    finally:
        cur.close()
        connect.close()

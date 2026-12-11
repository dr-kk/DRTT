from pathlib import Path

p = Path("/home/src/graph_construction/build_orthrus_graphs.py")
s = p.read_text()

old = "    for day in range(start, end):"

new = """    for day in range(start, end):
        if cfg.dataset.year_month == "2019-05" and os.environ.get("E12_RESUME_DAY"):
            resume_day = int(os.environ["E12_RESUME_DAY"])
            if day < resume_day:
                logger.info(f"RESUME: skipping existing day {day}")
                continue

        logger.info(f"CHECKPOINT: starting day {day}")"""

assert s.count(old) == 1, "Unexpected source structure"

s = s.replace(old, new, 1)

old_save = "                    torch.save(graph, graph_name)"

new_save = """                    temporary_name = graph_name + ".tmp"
                    torch.save(graph, temporary_name)
                    os.replace(temporary_name, graph_name)"""

assert s.count(old_save) == 1, "Unexpected save structure"

s = s.replace(old_save, new_save, 1)

compile(s, str(p), "exec")
p.write_text(s)

print("E12 RESUME PATCH SUCCESSFUL")

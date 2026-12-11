"""Build deterministic traffic groups and tentative targets from the SITE51 graph."""

from collections import Counter, defaultdict, deque
from itertools import permutations
from pathlib import Path
import math
import random
import xml.etree.ElementTree as ET

from common import BASE, FAULTS, digest, durations, read, write


def adjacency(links, removed=None):
    graph = defaultdict(set)
    for link in links:
        if link["id"] != removed:
            a, b = link["ends"]
            graph[a].add(b)
            graph[b].add(a)
    return graph


def shortest(graph, source, destination):
    paths, counts = {source: [source]}, {source: 1}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for peer in sorted(graph[node]):
            if peer not in paths:
                paths[peer] = [*paths[node], peer]
                counts[peer] = counts[node]
                queue.append(peer)
            elif len(paths[peer]) == len(paths[node]) + 1:
                counts[peer] += counts[node]
    return paths.get(destination), counts.get(destination, 0)


def topology_xml(topology):
    ns = "http://sndlib.zib.de/network"
    network = ET.Element("network", xmlns=ns)
    structure = ET.SubElement(network, "networkStructure")
    nodes = ET.SubElement(structure, "nodes")
    for record in topology["nodes"]:
        ET.SubElement(nodes, "node", id=record["id"])
    links = ET.SubElement(structure, "links")
    for record in topology["links"]:
        link = ET.SubElement(links, "link", id=record["id"])
        ET.SubElement(link, "source").text, ET.SubElement(link, "target").text = record["ends"]
    ET.SubElement(network, "demands")
    ET.indent(network, space="  ")
    return ET.tostring(network, encoding="utf-8", xml_declaration=True)


def runtime_router(device_id):
    return "n_" + device_id


def runtime_host(device_id):
    return "pc_" + runtime_router(device_id)


def validate(config, topology):
    nodes = {row["id"] for row in topology["nodes"]}
    links = topology["links"]
    expected = {"port_pairs": 34, "rrs": 7}
    if len(nodes) != 34 or Counter(item["source"] for item in links) != expected:
        raise ValueError("Expected the 34-device, 41-link SITE51 topology")
    ends = {frozenset(link["ends"]) for link in links}
    if len(ends) != len(links) or any(len(e) != 2 or not e.issubset(nodes) for e in ends):
        raise ValueError("Invalid or duplicate logical link")
    hosts = set(config["hosts"])
    if not hosts.issubset(nodes) or len(hosts) != len(config["hosts"]) or len(hosts) < 2:
        raise ValueError("Invalid SITE51 host placements")
    network = adjacency(links)
    if any(shortest(network, min(nodes), other)[0] is None for other in nodes):
        raise ValueError("SITE51 must be connected including the marked RRS relationships")
    inject, act, end = durations(config)
    if not all(isinstance(v, int) for v in (inject, act, end, config["history_frames"], *config["forecast_seconds"])):
        raise ValueError("Use whole seconds for timeline, history and forecast windows")
    if config["path_settle_timeout_s"] <= 0 or not 0 < config["max_event_lateness_s"] <= 5:
        raise ValueError("Invalid deadline tolerance or path readiness timeout")
    if inject < config["history_frames"] or act <= inject or end <= act:
        raise ValueError("Invalid phases for the configured RCA history")
    if not 0 < min(config["forecast_seconds"]) <= max(config["forecast_seconds"]) <= end-act:
        raise ValueError("Forecast windows must fit in the comparison interval")
    if set(config["faults"]) != set(FAULTS):
        raise ValueError("Configure the four SITE51 fault types")
    for record in config["faults"]["link_flap"]["levels"]:
        p = record["parameters"]
        if min(p["down_s"], p["up_s"]) <= 0 or not act < p["stable_at_s"] < end:
            raise ValueError("Invalid flap schedule")
    if any(not 1 <= r["parameters"]["corruption_percent"] <= 100
           for r in config["faults"]["link_packet_corruption"]["levels"]):
        raise ValueError("Corruption percentage must be positive")
    if not all(0 < r["parameters"]["worker_duty_fraction"] <= 1
               for r in config["faults"]["cpu_overload"]["levels"]):
        raise ValueError("Invalid CPU worker duty fraction")


def candidates(config, topology):
    links = topology["links"]
    network = adjacency(links)
    by_ends = {frozenset(link["ends"]): link for link in links}
    original_routers = {node["id"] for node in topology["nodes"] if node["original_type"] == "router"}
    result = []
    for a, b in permutations(config["hosts"], 2):
        path, count = shortest(network, a, b)
        if count != 1:
            continue
        for x, y in zip(path, path[1:]):
            link = by_ends[frozenset((x, y))]
            if link["source"] != "port_pairs" or link["source_port_pending"]:
                continue
            backup, _ = shortest(adjacency(links, link["id"]), a, b)
            if backup is None:
                continue
            router_choices = [n for n in (path[1:-1] or path) if n in original_routers]
            for router in router_choices:
                result.append(dict(path=path, source=runtime_host(a), destination=runtime_host(b),
                                   link_id=link["id"], link_direction=[x, y], bypass=backup, router_id=router))
    if not result:
        raise ValueError("No unique normal route with an eligible, bypassable link")
    return result


def choose_profiles(config, topology, seed, count, *, catalog=None):
    if catalog is None:
        catalog = candidates(config, topology)
    rng = random.Random(seed)
    link_owner, router_owner, pair_owner = {}, {}, {}
    used_routes = Counter()
    used_links = Counter()
    used_routers = Counter()
    if count < 3:
        splits = ["train"] * count
    else:
        held = max(1, math.floor(count * 0.15))
        splits = ["train", "validation", "test"]
        splits += ["validation"] * (held - 1) + ["test"] * (held - 1) + ["train"] * (count - 2 * held - 1)
    profiles = []
    for split in splits:
        def pair(row):
            return tuple(sorted((row["source"], row["destination"])))

        eligible = [
            c for c in catalog if link_owner.get(c["link_id"], split) == split
            and router_owner.get(c["router_id"], split) == split
            and pair_owner.get(pair(c), split) == split
        ]
        if not eligible:
            raise ValueError(f"Not enough disjoint host pairs, link and router targets for the {split} split")
        profile = min(eligible, key=lambda c: (used_routes[pair(c)], used_links[c["link_id"]],
                                               used_routers[c["router_id"]], rng.random()))
        link_owner[profile["link_id"]] = router_owner[profile["router_id"]] = pair_owner[pair(profile)] = split
        used_routes[pair(profile)] += 1
        used_links[profile["link_id"]] += 1
        used_routers[profile["router_id"]] += 1
        profiles.append({**profile, "split": split})
    return sorted(profiles, key=lambda row: ("train", "validation", "test").index(row["split"]))


def training_profiles(config, topology, seed, count):
    if count < 3:
        return choose_profiles(config, topology, seed, count)

    splits = ("train", "validation", "test")
    held = max(1, math.floor(count * 0.15))
    targets = {"train": count - 2 * held, "validation": held, "test": held}
    entries = [(p["link_id"], p["router_id"], tuple(sorted((p["source"], p["destination"]))), p)
               for p in candidates(config, topology)]

    def draw_plan(choice_seed, held_links):
        rng = random.Random(choice_seed)
        rows = list(entries)
        rng.shuffle(rows)
        owners = ({}, {}, {})
        assigned = {split: [] for split in splits}
        usage = {split: (Counter(), Counter(), Counter()) for split in splits}
        combinations = {split: Counter() for split in splits}
        directions = {split: Counter() for split in splits}

        def eligible(split):
            return [row for row in rows if all(owner.get(key, split) == split
                    for owner, key in zip(owners, row[:3], strict=True))]

        def draw(split, pool):
            if not pool:
                raise ValueError(f"No disjoint assignment available for {split}")

            def rank(row):
                counts = tuple(c[key] for c, key in zip(usage[split], row[:3], strict=True))
                forward = row[3]["source"], row[3]["destination"]
                return *counts, combinations[split][row[:3]], directions[split][forward], rng.random()

            row = min(pool, key=rank)
            for index, key in enumerate(row[:3]):
                owners[index][key] = split
                usage[split][index][key] += 1
            combinations[split][row[:3]] += 1
            directions[split][row[3]["source"], row[3]["destination"]] += 1
            assigned[split].append({**row[3], "split": split})

        # Reserve a small, varied holdout first. Give training access to the
        # remaining targets before filling the rest of the holdout profiles.
        for split in splits[1:]:
            for _ in range(held_links):
                draw(split, eligible(split))
            if len(usage[split][0]) < held_links:
                raise ValueError(f"Could not reserve distinct links for {split}")
        pool = eligible("train")
        for _ in range(targets["train"]):
            draw("train", pool)
        for split in splits[1:]:
            for _ in range(targets[split] - len(assigned[split])):
                draw(split, eligible(split))

        train, validation, test = (tuple(map(len, usage[s])) for s in splits)
        score = (train[0], train[2], min(validation[2], test[2]), train[1],
                 min(validation[1], test[1]), sum(validation) + sum(test))
        return score, [p for split in splits for p in assigned[split]]

    for reserve in range(min(3, held), 0, -1):
        best = None
        for choice_seed in range(seed, seed + 96):
            try:
                candidate = draw_plan(choice_seed, reserve)
            except ValueError:
                continue
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best:
            return best[1]
    raise ValueError("Could not assign training profiles with disjoint split groups")


def workload(config, seed):
    traffic = config["traffic"]
    total = durations(config)[-1]
    rng = random.Random(seed)
    rates = []
    while len(rates) < total:
        rate = rng.randrange(traffic["min_bps"] // 1000, traffic["max_bps"] // 1000 + 1) * 1000
        rates.extend([rate] * min(total - len(rates), traffic["block_s"]))
    return dict(seed=seed, protocol="UDP", payload_bytes=traffic["payload_bytes"],
                port=traffic["port"], requested_bps=rates)


def make_plan(config, topology, *, mode, seeds, seed_start):
    if seeds < 1:
        raise ValueError("At least one traffic profile is required")
    validate(config, topology)
    profile_picker = training_profiles if mode == "training" else choose_profiles
    profiles = profile_picker(config, topology, seed_start, seeds)
    cases, runs = [], []
    for index, profile in enumerate(profiles):
        seed = seed_start + index
        trace = workload(config, seed)
        background = dict(profile=profile, traffic=trace)
        for fault in ("normal", *FAULTS):
            suite = config["faults"].get(fault, {"levels": [{"level": None, "parameters": {}}], "actions": []})
            levels = suite["levels"][:1] if mode == "smoke" else suite["levels"]
            actions = suite["actions"][:1] if mode == "smoke" else suite["actions"]
            for level in levels:
                identity = background | dict(fault=fault, severity=level)
                case_id = f"{fault}-{seed}-{digest(identity)[:10]}"
                cases.append(dict(case_id=case_id, **identity))
                branches = [{"id": "none", "parameters": {}}, *actions]
                for idx, action in enumerate(branches):
                    runs.append(dict(run_id=f"{case_id}--{idx}-{action['id']}", case_id=case_id, action=action))
    bare = dict(schema="site51-v1", mode=mode, seeds=seeds, seed_start=seed_start, config=config,
                topology=topology, cases=cases, runs=runs)
    return bare | {"plan_hash": digest(bare)}


def prepare(output, *, mode, seeds, seed_start, config_path):
    plan = make_plan(read(config_path), read(BASE / "topology.json"), mode=mode, seeds=seeds, seed_start=seed_start)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", plan)
    (output / "network.xml").write_bytes(topology_xml(plan["topology"]))
    return plan


def load(batch):
    plan = read(Path(batch) / "plan.json")
    fingerprint = digest({k: v for k, v in plan.items() if k != "plan_hash"})
    if fingerprint != plan["plan_hash"]:
        raise ValueError("plan.json changed; prepare a new batch")
    if (Path(batch) / "network.xml").read_bytes() != topology_xml(plan["topology"]):
        raise ValueError("network.xml does not match the sealed plan")
    return plan

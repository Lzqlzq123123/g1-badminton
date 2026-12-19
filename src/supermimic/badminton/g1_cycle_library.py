"""Distil more whole-body skills as a routed family of motor networks.

Each expert uses the same physical goal, phase and measured tracking errors.
An expert and its local response are selected at the beginning of a stroke.
The inference package has no references to training trajectories.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .g1_cycle import Cycle, intent, train
from .g1_cycle_balance import plant
from .g1_cycle_reach import controller, endpoints


def signature(doc):
    return (doc["hand"], *doc["home"], *doc["point"], *doc["finish_home"], doc["lead"], doc["follow"])


class Experts:
    def __init__(self, components):
        self.goals = {}
        self.networks = {}
        for net, goals in components:
            for name, doc in goals.items():
                key = signature(doc)
                if name in self.goals or key in self.networks:
                    raise ValueError("Duplicate goal or conflicting expert " + name)
                self.goals[name] = doc
                self.networks[key] = net

    def generate(self, task):
        return self.networks[signature(task)].generate(task)


def load_manifest(path, device):
    cfg = json.loads(path.read_text())
    if cfg.get("format") != "g1_cycle_experts_v1" or not cfg["checkpoints"]:
        raise ValueError("Invalid cycle manifest")
    checkpoints = [path.parent / p for p in cfg["checkpoints"]]
    if any(p.suffix != ".pt" for p in checkpoints):
        raise ValueError("Expect standalone cycle checkpoints")
    expert = Experts(Cycle.load(x, device) for x in checkpoints)
    return expert, expert.goals


def local_response(item):
    src, window, threads = item
    key = src.name
    spec = json.loads((src / "metrics.json").read_text())
    data = dict(np.load(src / "control.npz"))
    sim, d, _ = plant(spec["hand"], threads)
    stop = spec["lead"]
    steps = slice(max(0, stop - window), stop)
    matrices = sim.linearize(
        data["q"][steps], data["v"][steps], data["ctrl"][steps], data["steps"][steps], pieces=3
    )[0]
    ref, J = endpoints(sim, d, data, stop)
    law = controller(
        matrices,
        data["K"][steps],
        J,
        sim.span,
        spec["hand"],
        effort=0.43,
        position=0.007,
        angle=0.006,
        speed=0.12,
        posture=0.045,
    )
    return {key + "_law": law, key + "_endpoint": ref, key + "_lift": 0.25, key + "_shift": 0.0}


def partition(skills, capacity, exclude):
    """Group whole examples, including every landing frame, within head rank."""
    seen = set(exclude)
    groups = []
    size = 0
    for path in skills:
        doc = intent(json.loads((path / "metrics.json").read_text()))
        key = signature(doc)
        n = doc["lead"] + doc["follow"] + 1
        if key in seen or n > capacity:
            raise ValueError("Duplicate or oversized motion " + path.name)
        seen.add(key)
        if not groups or size + n > capacity:
            groups.append([])
            size = 0
        groups[-1].append(path)
        size += n
    return groups


def assemble(root, checkpoints, laws, parents=None, *, share=False):
    """Bundle the learned laws and relative checkpoint locations."""
    from .g1_cycle_banks import compose, join_laws

    if share or any(p.suffix == ".json" for p in laws):
        all_laws = compose(root / "response.json", laws, parents)
    else:
        all_laws = join_laws(laws, parents or {})
        np.savez_compressed(root / "response.npz", **all_laws)
    cfg = dict(format="g1_cycle_experts_v1", checkpoints=[os.path.relpath(p, root) for p in checkpoints])
    (root / "students.json").write_text(json.dumps(cfg, indent=2))
    experts, docs = load_manifest(root / "students.json", "cpu")
    if any(k + "_law" not in all_laws for k in docs):
        raise ValueError("Missing flight response in the family")
    return len(docs)


def fit(args):
    import torch

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    config = {k: v for k, v in vars(args).items() if k != "resume"}
    cfg = json.loads(json.dumps(config, default=str))
    record = args.out / "config.json"
    if args.resume and cfg != json.loads(record.read_text()):
        raise ValueError("Different training arguments")
    record.write_text(json.dumps(cfg, indent=2))
    networks = [args.base]
    laws = [args.law]
    base, docs = Cycle.load(args.base)
    del base
    exclude = set(map(signature, docs.values()))
    groups = partition(args.skills, int(args.width * 5.3), exclude)
    if len(set(p.name for p in args.skills) | set(docs)) != len(args.skills) + len(docs):
        raise ValueError("Duplicate stroke names")
    if args.base.suffix == ".json":
        networks = [args.base.parent / p for p in json.loads(args.base.read_text())["checkpoints"]]
    # Keep the subprocesses CUDA-free, including on hosts using fork.
    tasks = [(path, args.window, args.threads) for path in args.skills]
    cache = args.out / "feedback"
    cache.mkdir(exist_ok=args.resume)
    todo = [t for t in tasks if not (cache / (t[0].name + ".npz")).is_file()]
    if todo:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for item, data in zip(todo, pool.map(local_response, todo), strict=True):
                p = cache / (item[0].name + ".npz")
                np.savez_compressed(p.with_suffix(".tmp.npz"), **data)
                p.with_suffix(".tmp.npz").replace(p)
                print("calibrated", item[0].name, flush=True)
    for j, group in enumerate(groups):
        folder = args.out / f"expert_{j:02}"
        checkpoint = folder / "cycle.pt"
        if not checkpoint.exists():
            if folder.exists():
                # Keep partial weights from preemption, resume this expert afresh.
                backup = next(
                    path
                    for k in range(1000)
                    if not (path := folder.with_name(folder.name + f"_partial{k}")).exists()
                )
                folder.rename(backup)
            opts = SimpleNamespace(
                out=folder,
                skills=group,
                iterations=args.iterations,
                device=args.device,
                seed=args.seed + j,
                width=args.width,
                batch=512,
                lr=0.0007,
                ridge=1.0e-7,
            )
            train(opts)
        networks.append(checkpoint)
    laws.extend(cache / (t[0].name + ".npz") for t in tasks)
    parents = json.loads(args.parents.read_text()) if args.parents else None
    print(
        "total goals",
        assemble(args.out, networks, laws, parents, share=getattr(args, "share_laws", False)),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", nargs="+", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--parents", type=Path)
    p.add_argument(
        "--share-laws",
        action="store_true",
        help="Write a portable response.json referencing each controller once",
    )
    p.add_argument("--seed", type=int, default=972114)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--window", type=int, default=27)
    p.add_argument("--iterations", type=int, default=2400)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--resume", action="store_true")
    fit(p.parse_args())

"""Package or rerun closed-loop cases without original teachers or recorded motions.

Each definition contains only model settings, seed and initial conditions.
The recorded aggregate and digests are checked AFTER simulation. The child
process never receives reference states, hit positions or motor commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

FILES = {
    "frozen_prefix",
    "landing_policy",
    "contact_policy",
    "rescue",
    "followup_rescue",
    "contact_detector",
    "cover_policy",
    "receive_policy",
    "readiness_policy",
    "decision_policy",
    "offense_policy",
    "timing_policy",
    "clearance_policy",
    "windup_policy",
    "pitch_policy",
    "forward_policy",
    "excitation_profile",
    "follow",
    "continuation",
    "transition",
    "partner_policy",
    "rally_policy",
    "duel_policy",
    "duel_other",
    "model",
    "law",
    "policy",
    "inverse",
    "guard",
    "lift_reflex",
    "field",
    "steer",
    "test_goals",
    "placement",
    "recover",
    "picker",
    "preference",
    "sight_picker",
    "route_policy",
    "runup_policy",
    "calibrate",
}
REPEATED = {
    "tread",
    "landing_bank",
    "contact_bank",
    "wrist",
    "reflex",
    "footwork",
    "sight_footwork",
    "impact_states",
}
MODES = {"match": "g1_cycle_match", "trials": "g1_cycle_native"}
VERSION = "g1_motor_bundle_1"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def file_in(root, path):
    dest = (root / path).resolve()
    if not dest.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside bundle: {path}")
    return dest


def movement(path):
    result = {}
    with np.load(path, allow_pickle=False) as data:
        for key in ("initial_0", "initial_1", "motor_0", "motor_1", "q", "ball", "after_q"):
            if key in data:
                result[key] = hashlib.sha256(data[key].tobytes()).hexdigest()
    return result


def point_summary(folder):
    d = json.loads((folder / "metrics.json").read_text())
    audit = folder.with_name(folder.name + "_audit")
    report = json.loads((audit / "metrics.json").read_text())
    # A fall ends the simulation immediately. There is no recovery
    # interval to audit in that case. Keep the failed outcome in the data.
    fall = d["fault"] == "fall" and report.get("fault") == "fall" and any(report.get("during_falls", []))
    recovery_ok = report.get("recovery_error") == 0.0 or (fall and "recovery_error" not in report)
    matching = report.get("contacts") == d["contacts"] and report.get("net_crossings") == d["net_crossings"]
    if not (matching and recovery_ok and report["same_grid"]) or any(
        report.get(k) != 0.0 for k in ("max_motor_q_error", "max_ball_error")
    ):
        raise ValueError("Only export independently re-stepped rallies")
    jumps = [sum(x["side"] == i and x["bilateral_cycle"] for x in d["cycles"]) for i in (0, 1)]
    return dict(
        contacts=d["contacts"],
        nets=d["net_crossings"],
        fault=d["fault"],
        duration=d["duration"],
        strict_by_side=jumps,
        arrays=movement(folder / "pair.npz"),
        **({k: d[k] for k in ("winner", "decision")} if "winner" in d else {}),
    )


def batch_summary(data):
    if "rows" in data:
        rows = data["rows"]
        fields = ("chosen", "contact", "cross", "return_stable", "fall", "bilateral_cycle")
        out = {k: sum(bool(x.get(k)) for x in rows) for k in fields}
    else:
        rows = data["matches"]
        out = dict(
            stable=sum(x["stable"] for x in rows),
            nets=sum(x["nets"] for x in rows),
            stable8=sum(x["stable"] and x["nets"] >= 8 for x in rows),
            both=sum(
                x["stable"] and len({c["side"] for c in x["cycles"] if c["bilateral_cycle"]}) == 2
                for x in rows
            ),
        )
        if any("winner" in x for x in rows):
            winners = [x["winner"] for x in rows]
            out["wins"] = [winners.count(i) for i in (0, 1)]
            out["undecided"] = winners.count(None)
            if sum(out["wins"]) + out["undecided"] != len(rows):
                raise ValueError("Invalid winner")
    return dict(count=len(rows), **out)


def read_case(root, name):
    if Path(name).name != name or not name.isidentifier():
        raise ValueError("Use a simple case name")
    path = root / name
    if path.is_dir():
        if (path / "metrics.json").exists():
            config = json.loads((path / "metrics.json").read_text())["config"]
            return "match", config, point_summary(path)
        config = json.loads((path / "summary.json").read_text())["config"]
        data = dict(matches=[json.loads(x) for x in (path / "results.jsonl").read_text().splitlines()])
        return "match", config, batch_summary(data)
    data = json.loads(path.with_suffix(".json").read_text())
    return "trials", data["config"], batch_summary(data)


def support_pattern(config):
    return "transfer_*.npz" if config.get("transfer_support") else "init_*.npz"


def export(src, dest, cases, append=False, courses=()):
    if not cases and not courses:
        raise ValueError("Specify cases or training courses")
    src, dest = src.resolve(), dest.resolve()
    index = dest / "bundle.json"
    if append:
        manifest = json.loads(index.read_text())
        if manifest["format"] != VERSION:
            raise ValueError("Unsupported bundle version")
    else:
        dest.mkdir(exist_ok=False, parents=True)
        manifest = dict(format=VERSION, files={}, cases={})

    def copy_asset(path):
        source = file_in(src, Path(path))
        relative = str(source.relative_to(src))
        target = file_in(dest, relative)
        checksum = digest(source)
        if relative in manifest["files"]:
            if checksum != manifest["files"][relative] or digest(target) != checksum:
                raise ValueError("Asset changed: " + relative)
            return relative
        if relative == "bundle.json" or source.suffix not in (".json", ".npz", ".pt"):
            raise ValueError("Not a model asset: " + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest["files"][relative] = checksum
        if source.name == "students.json":
            for weight in json.loads(source.read_text())["checkpoints"]:
                if Path(weight).is_absolute():
                    raise ValueError("Expected relative expert references")
                copy_asset(source.parent / weight)
        if source.name == "response.json":
            from .g1_cycle_banks import manifest as response_index

            banks, _ = response_index(source)
            for bank in banks:
                copy_asset(bank)
        return relative

    for name in cases:
        kind, config, expected = read_case(src, name)
        for key in FILES | REPEATED:
            if config.get(key):
                if key in REPEATED:
                    config[key] = [copy_asset(x) for x in config[key]]
                else:
                    config[key] = copy_asset(config[key])
        config.pop("out", None)
        item = dict(kind=kind, config=config, expected=expected)
        if name in manifest["cases"] and manifest["cases"][name] != item:
            raise ValueError("A different case already has this name")
        manifest["cases"][name] = item
        print(name, {k: v for k, v in expected.items() if k != "arrays"}, flush=True)
    for name in courses:
        if not name.isidentifier():
            raise ValueError("Invalid course name")
        cfg = json.loads((src / name / "config.json").read_text())
        if cfg.pop("version") != 1 or cfg.pop("width") != 195:
            raise ValueError("Expected a full-body student checkpoint")
        cfg.pop("out")
        for key in FILES | REPEATED | {"resume"}:
            if cfg.get(key):
                cfg[key] = [copy_asset(v) for v in cfg[key]] if key in REPEATED else copy_asset(cfg[key])
        folders = []
        for folder in cfg.get("support_data") or []:
            base = file_in(src, folder)
            files = sorted(base.glob(support_pattern(cfg)))
            if not files:
                raise ValueError("Missing training start states")
            for path in files:
                copy_asset(path)
            folders.append(str(base.relative_to(src)))
        cfg["support_data"] = folders
        table = manifest.setdefault("courses", {})
        if name in table and table[name] != cfg:
            raise ValueError("Training configuration changed")
        table[name] = cfg
        print(name, "training", cfg["worlds"], "worlds", cfg["iterations"], "updates", flush=True)
    temp = dest / "bundle.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    temp.replace(index)


def check(root):
    root = root.resolve()
    manifest = json.loads((root / "bundle.json").read_text())
    if manifest["format"] != VERSION:
        raise ValueError("Unsupported bundle version")
    for filename, checksum in manifest["files"].items():
        if digest(file_in(root, filename)) != checksum:
            raise ValueError("Unexpected checkpoint contents: " + filename)
        if Path(filename).name == "response.json":
            from .g1_cycle_banks import manifest as response_index

            banks, _ = response_index(file_in(root, filename))
            if any(str(file_in(root, p).relative_to(root)) not in manifest["files"] for p in banks):
                raise ValueError("Response archive missing from bundle")
    return manifest


def arguments(config):
    for key, value in config.items():
        if key == "out" or not key.isidentifier():
            raise ValueError("Invalid argument name")
        if value is None or value is False or value == []:
            continue
        flag = "--" + key.replace("_", "-")
        if key in REPEATED:
            for path in value:
                yield flag
                yield path
        else:
            yield flag
            if value is not True:
                yield from map(str, value if isinstance(value, list) else [value])


def course_arguments(root, manifest, name, iterations=None):
    """Rebuild PPO flags with paths rooted exclusively in the model package."""
    root = root.resolve()
    cfg = dict(manifest["courses"][name])

    def path(key):
        if key not in manifest["files"]:
            raise ValueError("Untracked model file " + key)
        return str(file_in(root, key))

    for key in FILES | REPEATED | {"resume"}:
        if cfg.get(key):
            cfg[key] = [path(v) for v in cfg[key]] if key in REPEATED else path(cfg[key])
    supports = []
    for folder in cfg.get("support_data") or []:
        d = file_in(root, folder)
        actual = {str(p.relative_to(root)) for p in d.glob(support_pattern(cfg))}
        wanted = {
            p for p in manifest["files"] if Path(p).parent == Path(folder) and Path(p).match(support_pattern(cfg))
        }
        if not wanted or wanted != actual:
            raise ValueError("Unexpected stance samples")
        supports.append(str(d))
    cfg["support_data"] = supports
    if iterations is not None:
        if iterations < 1:
            raise ValueError("Positive number of training updates required")
        cfg["iterations"] = iterations
    flags = list(arguments(cfg))
    if cfg.get("probe") is False:
        flags.append("--no-probe")
    return flags


def train(root, out, name, iterations=None):
    if out.exists() or out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a new training directory outside the bundle")
    flags = course_arguments(root, check(root), name, iterations)
    subprocess.run(
        [sys.executable, "-m", "supermimic.badminton.g1_cycle_rl", "--out", str(out.resolve()), *flags],
        check=True,
    )


def resolve_assets(root, manifest, config):
    def asset(path):
        if path not in manifest["files"]:
            raise ValueError("Missing asset: " + path)
        return str(file_in(root, path))

    out = dict(config)
    for key in FILES | REPEATED:
        val = out.get(key)
        if val:
            out[key] = [asset(x) for x in val] if key in REPEATED else asset(val)
    return out


def fresh_config(item, seed, duration, opening=None):
    """Reuse a single match controller without reading prior outcomes or serves."""
    cfg = dict(item["config"])
    if item["kind"] != "match" or len(cfg["keys"]) != 1:
        raise ValueError("Choose a single match preset")
    if seed < 0 or not np.isfinite(duration) or duration < 1.0:
        raise ValueError("Specify a nonnegative seed and at least one second of play")
    if opening is not None:
        state = np.array(opening, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all() or state[2] <= 0.013:
            raise ValueError("A serve is a finite position above ground and a velocity")
        cfg["zone"] = None
    cfg.update(seed=seed, duration=duration, opening=opening, trials=1, workers=1)
    return cfg


def execute(mode, folder, config, log):
    cmd = [
        sys.executable,
        "-m",
        "supermimic.badminton." + MODES[mode],
        "--out",
        str(folder),
        *arguments(config),
    ]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with log.open("x") as stream:
        subprocess.run(cmd, env=env, stdout=stream, check=True)


def play(root, out, case, seed, duration, opening=None):
    out = out.resolve()
    if out.is_relative_to(root.resolve()):
        raise ValueError("Write new rallies outside the model bundle")
    if out.exists() or out.with_name(out.name + "_audit").exists():
        raise FileExistsError(out)
    manifest = check(root)
    cfg = fresh_config(manifest["cases"][case], seed, duration, opening)
    out.parent.mkdir(parents=True, exist_ok=True)
    execute("match", out, resolve_assets(root, manifest, cfg), out.with_name(out.name + ".log"))
    result = point_summary(out)
    print(json.dumps({k: v for k, v in result.items() if k != "arrays"}, indent=2))
    return result


def run(root, out, selected, workers=0):
    out = out.resolve()
    if out.is_relative_to(root.resolve()):
        raise ValueError("Write verification results outside the model bundle")
    manifest = check(root)
    out.mkdir(exist_ok=True, parents=True)
    for key in selected:
        if not key.isidentifier():
            raise ValueError("Invalid case name")
        item = manifest["cases"][key]
        mode = item["kind"]
        config = dict(item["config"])
        if workers:
            config["workers"] = workers
        config = resolve_assets(root, manifest, config)
        folder = out / key if mode == "match" else out / (key + ".json")
        if folder.exists() or (out / (key + "_audit")).exists():
            raise FileExistsError(folder)
        execute(mode, folder, config, out / (key + ".log"))
        observed = read_case(out, key)[2]
        expected = item["expected"]
        # v1 exports predate point scoring. Keep the original digests mandatory.
        comparable = observed.copy()
        if "winner" in observed and "winner" not in expected:
            comparable.pop("winner")
            comparable.pop("decision")
        success = comparable == expected
        (out / (key + ".check.json")).write_text(json.dumps(dict(exact=success, observed=observed), indent=2))
        print(
            key,
            "exact" if success else "different",
            {k: v for k, v in observed.items() if k != "arrays"},
            flush=True,
        )
        if not success:
            raise RuntimeError("Rollout differs from reference, see " + str(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    save = sub.add_parser("export")
    save.add_argument("src", type=Path)
    save.add_argument("dest", type=Path)
    save.add_argument("cases", nargs="*")
    save.add_argument("--courses", nargs="+", default=[])
    learn = sub.add_parser("train")
    learn.add_argument("root", type=Path)
    learn.add_argument("out", type=Path)
    learn.add_argument("course")
    learn.add_argument("--iterations", type=int)
    save.add_argument("--append", action="store_true")
    show = sub.add_parser("check")
    show.add_argument("root", type=Path)
    verify = sub.add_parser("run")
    verify.add_argument("root", type=Path)
    verify.add_argument("out", type=Path)
    verify.add_argument("cases", nargs="+")
    verify.add_argument("--workers", type=int, default=0)
    fresh = sub.add_parser("play", help="Simulate a fresh rally with a new seed or a six-value shuttle state")
    fresh.add_argument("root", type=Path)
    fresh.add_argument("out", type=Path)
    fresh.add_argument("case")
    fresh.add_argument("--seed", type=int, required=True)
    fresh.add_argument("--duration", type=float, default=60.0)
    fresh.add_argument("--opening", nargs=6, type=float)
    opts = parser.parse_args()
    if opts.mode == "export":
        export(opts.src, opts.dest, opts.cases, opts.append, opts.courses)
    elif opts.mode == "train":
        train(opts.root, opts.out, opts.course, opts.iterations)
    elif opts.mode == "play":
        play(opts.root, opts.out, opts.case, opts.seed, opts.duration, opts.opening)
    elif opts.mode == "run":
        run(opts.root, opts.out, opts.cases, opts.workers)
    else:
        data = check(opts.root)
        print(len(data["files"]), "assets", list(data["cases"]), "courses", list(data.get("courses", {})))

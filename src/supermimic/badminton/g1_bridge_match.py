"""Replay a native exchange setup with a shared student for both hands."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .g1_reproduce import command


def flags(source, student, out, seconds, seed, handoff):
    config = json.loads((source / "metrics.json").read_text())["config"]
    if "plans" in config or config.get("proposal"):
        raise ValueError(
            "Use an exchange setup without guided plans or pulse proposals"
        )
    if out.exists():
        raise FileExistsError(out)
    if handoff is not None and not 1 <= handoff <= config["lead"] - 2:
        raise ValueError("Invalid solver handoff tick")
    config.update(swings=[student, student], seed=seed, swing_ticks=handoff)
    return command(config, out, limit=seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "student", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=199283)
    parser.add_argument(
        "--handoff", type=int, help="Number of neural ticks before solver refinement"
    )
    module, options = flags(**vars(parser.parse_args()))
    subprocess.run([sys.executable, "-m", module, *options], check=True)

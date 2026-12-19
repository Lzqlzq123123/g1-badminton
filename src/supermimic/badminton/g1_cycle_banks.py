"""Store only the new response parameters when extending a skill library.

Flat NPZ files retain their original layout. A relative index uses disjoint
additive laws so inference still receives the full original arrays, including
the shared adapter names that were previously in each combined file.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

FORMAT = "g1_cycle_response_v1"


def manifest(path):
    data = json.loads(path.read_text())
    banks = data.get("banks")
    if data.get("format") != FORMAT or not isinstance(banks, list) or not banks:
        raise ValueError("Unsupported response manifest")
    if any(not isinstance(x, str) or Path(x).suffix != ".npz" or Path(x).is_absolute() for x in banks):
        raise ValueError("Expected relative NPZ references")
    return [path.parent / x for x in banks], data["parents"]


def join_laws(paths, parents):
    table = dict(combined=np.array(False))
    for p in paths:
        with np.load(p, allow_pickle=False) as data:
            if bool(data.get("combined", False)):
                raise ValueError("Expected additive residuals")
            for name in data:
                if name in ("combined", "config"):
                    continue
                if name in table:
                    raise ValueError("Duplicate control parameter " + name)
                table[name] = data[name]
    for child, parent in parents.items():
        if (
            child + "_law" not in table
            or parent + "_law" not in table
            or child.rsplit("_", 1)[-1] != parent.rsplit("_", 1)[-1]
            or child == parent
            or child + "_parent" in table
        ):
            raise ValueError("Invalid shared terminal actor " + child)
        table[child + "_parent"] = np.array(parent)
    return table


def compose(path, paths, parents=None):
    """Flatten inherited indices to avoid recursion and circular references."""
    files = []
    names = dict(parents or {})
    for p in paths:
        if p.suffix == ".json":
            banks, extra = manifest(p)
            if names.keys() & extra.keys():
                raise ValueError("Repeated inherited actor")
            names.update(extra)
            files.extend(banks)
        elif p.suffix == ".npz":
            files.append(p)
        else:
            raise ValueError("Need NPZ banks or a response index")
    if not files:
        raise ValueError("No response parameters supplied")
    expected = join_laws(files, names)
    data = dict(format=FORMAT, banks=[os.path.relpath(p, path.parent) for p in files], parents=names)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
    return expected


@contextmanager
def read_laws(path):
    path = Path(path)
    if path.suffix == ".json":
        yield join_laws(*manifest(path))
    else:
        with np.load(path, allow_pickle=False) as data:
            yield data


def load_laws(path):
    with read_laws(path) as data:
        return dict(data)

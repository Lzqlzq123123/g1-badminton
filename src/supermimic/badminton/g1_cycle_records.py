"""Save measured outcomes separately from the policy bundle, then verify the export."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

from .g1_cycle_bundle import check, read_case

VERSION = "g1_records_1"
GUIDE = """# 全身学生仿真记录

用 summary.csv 找用例，再到 cases 目录读逐次结果。trials 表示独立单球，match 表示批量双机对打，example 表示单独选取并复算的一局。空白字段表示该字段不适用。不同实验会复用种子，不能将记录总行数当作独立样本量或训练步数。

批量对打原始字段 stable8 包含到时截断。技术报告的稳定长回合要求自然结束、双方站稳且至少过网 8 次。用 g1_cycle_evidence 的 finished8 和 bounded8 字段分别查看全部稳定长回合以及同时满足接触与关节筛选的子集。双机回合的这套筛选要求双方关节越限都不超过 0.10 rad，自碰几何重叠不超过 2 cm，足底几何重叠不超过 4 cm。它是仿真筛选条件，不能用于真机安全判断。

在代码环境里，解压后进入 cases 文件夹可运行以下命令。

    python -m supermimic.badminton.g1_cycle_evidence recoveryHoldC recoveryHoldD --limits --sequences
    python -m supermimic.badminton.g1_cycle_evidence runupHoldA.json runupHoldC.json

bundle.json 是这次导出对应的模型文件哈希、用例和期望值快照。原始记录中的路径来自训练主机。用模型包中的相对路径配置复算。视频用例保存指标和独立审计，电机和球路数组按哈希复核，不作为学生输入。逐局标签以原始数据为准。
"""


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode()


def verify(path):
    with zipfile.ZipFile(path) as z:
        header = json.loads(z.read("index.json"))
        files = header["files"]
        if header["format"] != VERSION or sorted(z.namelist()) != sorted(["index.json", *files]):
            raise ValueError("Unexpected file list")
        for key, expected in files.items():
            with z.open(key) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError("Changed file " + key)
        cases = json.loads(z.read("bundle.json"))["cases"]
        counts = dict(cases=len(cases), attempts=sum(c["expected"].get("count", 0) for c in cases.values()))
        if counts != header["counts"]:
            raise ValueError("Inconsistent case count")
        return counts


def export(root, bundle, out):
    if out.exists():
        raise FileExistsError(out)
    manifest = check(bundle)
    files, cases = {}, manifest["cases"]
    csv_text = io.StringIO()
    keys = ("count", "chosen", "contact", "cross", "return_stable", "fall", "bilateral_cycle",
            "stable", "nets", "stable8", "both", "undecided", "contacts", "duration", "fault", "winner")
    writer = csv.DictWriter(csv_text, fieldnames=("case", "kind", *keys), extrasaction="ignore")
    writer.writeheader()
    with TemporaryDirectory(dir=out.parent) as tmp:
        archive = Path(tmp) / "records.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
            def add(k, content):
                if k in files or k == "index.json":
                    raise ValueError("Duplicate entry " + k)
                files[k] = hashlib.sha256(content).hexdigest()
                z.writestr(k, content)

            add("bundle.json", dump(manifest))
            add("README.md", GUIDE.encode())
            for i, (name, case) in enumerate(sorted(cases.items()), 1):
                kind, _, observed = read_case(root, name)
                expected = case["expected"]
                if "winner" in observed and "winner" not in expected:
                    observed.pop("winner")
                    observed.pop("decision", None)
                if kind != case["kind"] or observed != expected:
                    raise ValueError("Disagree with model export for " + name)
                if kind == "trials":
                    paths = [name + ".json"]
                elif "arrays" in expected:
                    paths = [name + "/metrics.json", name + "_audit/metrics.json"]
                    kind = "example"
                else:
                    paths = [name + "/results.jsonl", name + "/summary.json"]
                for key in paths:
                    add("cases/" + key, (root / key).read_bytes())
                writer.writerow(dict(case=name, kind=kind, **observed))
                if not i % 50:
                    print(i, len(cases), flush=True)
            add("summary.csv", csv_text.getvalue().encode("utf-8-sig"))
            for suffix in ("paired", "limits", "sequences"):
                for p in sorted(root.glob("*." + suffix + ".json")):
                    pair = p.name.split(".")[0]
                    if any(pair.startswith(a + "_") and pair[len(a)+1:] in cases for a in cases):
                        add("comparisons/" + p.name, p.read_bytes())
            totals = dict(cases=len(cases), attempts=sum(c["expected"].get("count", 0) for c in cases.values()))
            z.writestr("index.json", dump(dict(format=VERSION, counts=totals, files=files)))
        result = verify(archive)
        # Publish the checked archive without replacing any earlier snapshot.
        out.hardlink_to(archive)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--bundle", type=Path)
    args = p.parse_args()
    if bool(args.root) != bool(args.bundle):
        p.error("Supply both --root and --bundle to create an archive, or neither to check it")
    print(export(args.root, args.bundle, args.out) if args.root else verify(args.out))

#!/usr/bin/env python3
"""G1 终版入口。只读取同目录下的源码包和最终模型。"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "最终模型"
SOURCE = ROOT / "G1_全身学生_代码.zip"
SOURCE_HASH = "81c0162f31a76c79788b61394b73d3b2ccfb82c44165cfb2be27618615e55263"
MODEL_HASH = "67bef7e58018c34d597e73d609d4dd8f9c9f9d6c6be686fb9535cc08f7c242ec"


def verify_file(path, reference):
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference:
        raise SystemExit(f"文件校验未通过，已停止运行。请检查 {path}")


def main():
    parser = argparse.ArgumentParser(description="两台 G1 羽毛球闭环仿真")
    modes = parser.add_subparsers(dest="mode")
    modes.add_parser("check", help="检查源码、模型清单和所有模型资产")
    verify = modes.add_parser("verify", help="复算精选对局，逐项比较轨迹摘要")
    play = modes.add_parser("play", help="使用相同模型运行新开局")
    play.add_argument("--seed", type=int, required=True, help="非负整数种子")
    play.add_argument("--duration", type=float, default=32.0, help="最长仿真秒数")
    play.add_argument("--opening", type=float, nargs=6, metavar=("X", "Y", "Z", "VX", "VY", "VZ"),
                      help="可选的初始球位和球速，单位为米和米每秒")
    for cmd in (verify, play):
        cmd.add_argument("--out", type=Path, help="可选的新目录，用来保存结果和审计文件")
    args = parser.parse_args()
    output = getattr(args, "out", None)
    if output is not None:
        output = output.expanduser().resolve()
        if output.exists() or MODEL.resolve() in output.parents:
            parser.error("请使用最终模型之外、尚不存在的新目录")
    interpreter = ROOT.parent / "supermimic_ws/supermimic/.venv/bin/python"
    python = os.environ.get("G1_PYTHON") or (str(interpreter) if interpreter.is_file() else sys.executable)
    verify_file(SOURCE, SOURCE_HASH)
    verify_file(MODEL / "bundle.json", MODEL_HASH)
    with tempfile.TemporaryDirectory(prefix="g1-court-") as tmp:
        temp = Path(tmp)
        with zipfile.ZipFile(SOURCE) as src:
            src.extractall(temp)
        repo = temp / "g1-badminton"
        env = os.environ.copy()
        env.update(PYTHONPATH=str(repo / "src"), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        cmd = [python, "-m", "supermimic.badminton.g1_cycle_bundle"]
        target = output or (temp / "result")
        if args.mode == "verify":
            cmd.extend(["run", str(MODEL), str(target), "fight87b", "--workers", "1"])
        elif args.mode == "play":
            cmd.extend(["play", str(MODEL), str(target / "point"), "fight87b",
                        "--seed", str(args.seed), "--duration", str(args.duration)])
            if args.opening is not None:
                cmd.extend(["--opening", *map(str, args.opening)])
        else:
            cmd.extend(["check", str(MODEL)])
        proc = subprocess.run(cmd, cwd=repo, env=env)
        if proc.returncode:
            raise SystemExit(proc.returncode)
        if output:
            print("结果已保存到", output)


if __name__ == "__main__":
    main()

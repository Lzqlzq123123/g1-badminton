# G1 Badminton · 宇树双足机器人羽毛球仿真

两台 29 自由度 G1 在 MuJoCo 中使用球拍击打同一只羽毛球。这里保存了从视频动作重建、运动控制训练、全身轨迹优化到对抗策略和仿真评估的研究代码。

**[第 87 段终版模型与复现](FINAL.md)** · [训练与实验记录](CYCLE.md) · [早期技术报告](REPORT.md) · [羽毛球模块](src/supermimic/badminton) · [测试](tests) · [上游说明](SUPERMIMIC.md)

第 87 段的[启动脚本](tools/运行.py)随源码提供。推理需要另备本地的 `最终模型/` 目录，权重、训练数据和展示视频均未上传。已有模型的用户可以按[终版说明](FINAL.md#本机快速使用)复现这一局或更换开局。

## 运行模式

| 模式 | 输入及限制 | 入口 |
|---|---|---|
| 全身学生闭环对练 | 三维位置观测、步法选择、全身动作蒸馏、末端纠偏和残差 PPO。终版模型包可复核第 87 段或重新发球 | [g1_cycle_bundle.py](src/supermimic/badminton/g1_cycle_bundle.py) |
| 引导模仿（第 34、35 段） | 使用完整视频的骨架、未来击球时刻和预优化控制计划，执行时根据球态修正挥拍 | [g1_rally.py](src/supermimic/badminton/g1_rally.py) |
| 状态闭环对抗（第 33 段） | 读取仿真球的三维位置与速度，结合有限技能库及战术策略选择回球 | [g1_exchange.py](src/supermimic/badminton/g1_exchange.py) |

上述模式都通过物理接触生成出球。当前没有实现从相机图像到关节指令的纯视觉自主控制。视频预处理使用离线多帧信息。历史长回合的计算时间超过实际播放时间。

## 安装与快速检查

使用 Linux、Python 3.13 和 uv。原生求解器依赖支持 OpenMP 的 C++17 编译器和 Eigen 3 头文件（Ubuntu 包为 `g++`、`libeigen3-dev`）。并行训练需要兼容的 NVIDIA GPU 和驱动。锁文件要求本项目与 mjlab_research 位于同一父目录。

从已经克隆或解压的项目根目录开始，在没有同名依赖目录时执行以下命令。

```bash
git clone https://github.com/HybridRobotics/mjlab_research.git ../mjlab_research
git -C ../mjlab_research checkout --detach 379c55e88b1dec73f93943e524a879b2ebbf45c5
uv sync --locked --python 3.13 --group dev
# 部分视频和渲染模块另需以下依赖
uv pip install opencv-python av moderngl
```

在 Bash 中用已有虚拟环境跑核心测试。测试无需比赛录像和训练检查点。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q \
  tests/test_badminton_{physics,video_flight,g1_exchange,g1_aim,g1_rally,g1_tactics,g1_pupil,g1_reproduce}.py
.venv/bin/python -m supermimic.badminton.g1_exchange --help
```

## 训练和数据入口

源码位于 [src/supermimic/badminton](src/supermimic/badminton)。各阶段单独运行，可用 `.venv/bin/python -m supermimic.badminton.<模块名> --help` 查看参数。

| 阶段 | 主要模块 |
|---|---|
| 离线关键点与球检测 | `video_rallies`、`video_motion`、`video_flight` |
| 基础动作跟踪与残差 PPO | `mimic_train`、`mimic_motor`、`motor_ppo` |
| 轨迹优化、反馈与瞄准 | `g1_fit`、`g1_plan.cc`、`g1_ddp`、`g1_aim` |
| 学生网络、意图与战术策略 | `g1_pupil`、`intent_rl`、`g1_sequence`、`g1_tactics` |
| 物理复算与评估 | `g1_reproduce`、`g1_audit`、`g1_similarity` |

**发布范围**为源码、配置、依赖锁、测试及文档。训练需另备人体动作数据、比赛视频与标注。视频提取另需 Ultralytics、YOLO11s-Pose 和 TrackNetV3 权重。使用 GPU 视觉推理前请检查 ONNX Runtime 的 CUDA provider。历史演示依赖的训练检查点、技能库、控制计划和实验输出未随源码分发，无法仅凭此仓库直接复现 270 拍演示。

早期实验见 [基础对练](BADMINTON.md)、[全场训练](FULLCOURT.md) 和 [跳杀训练](POWER_RL.md)。其中命令沿用各自实验目录。早期 deadline_play 载入的配套脚本保存在 [legacy](legacy)，其余临时实验目录未打包。

## 来源

基于 [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) 修改，保留 [Apache-2.0 许可证](LICENSE)。本分支增加了羽毛球仿真与训练模块、空间跟踪表示、训练与导出入口改动、测试和实验说明。配套依赖使用 [mjlab_research](https://github.com/HybridRobotics/mjlab_research)。外部数据、模型和依赖请按各自来源的使用条件获取。

## 联合训练实验

[教师动作蒸馏、残差 PPO 和原生双机验证](BRIDGE.md)

# G1 Badminton

两台宇树 G1 在 MuJoCo 中进行羽毛球对练。每台机器人根据来球选择步法，协调 29 个关节完成跑动、起跳、挥拍和落地。每次触球时，拍面角度和挥拍速度都会改变球路。

[实测结果](#实测结果) · [快速开始](#快速开始) · [复现与导出](#复现对打) · [架构](#控制架构)

## 精选回合 · 全场原速

**27.21 秒 · 19 次过网 · 4 次双脚跳杀**

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/rally-still.webp">
  <img src="docs/media/rally.webp" alt="两台 G1 从防守挑球开始对练，蓝方左手持拍，红方右手持拍。双方跑动接杀，最终红方将球打入界内得分。">
</picture>

蓝方左手持拍，红方右手持拍。黄绿色轨迹标出球路，底栏显示上一拍的出球速度。画面按仿真时间播放，直到红方界内得分、双方站稳。[放大查看全场](docs/media/rally.webp?raw=1)

### 双脚跳杀 · 0.4 倍慢放

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/jump-smash-still.webp">
  <img src="docs/media/jump-smash.webp" alt="左侧为蓝方第 12 拍，右侧为红方第 7 拍。慢放按触球时刻对齐，展示助跑、蹬地、腾空击球、随挥和落地。">
</picture>

左侧是蓝方第 12 拍，右侧是红方第 7 拍。两次跳杀按触球时刻对齐，便于比较蹬地、挥拍和落地。离地高度按触球时较低一侧的足底测量。[放大查看慢动作](docs/media/jump-smash.webp?raw=1)

| 击球方 | 离地高度 | 出球速度 |
| --- | ---: | ---: |
| 蓝方 | 57 cm | 48.97 m/s |
| 红方 | 55 cm | 48.88 m/s |

## 实测结果

上方动图来自精选回合 `fight87b`。同一套控制器在开发集 `fullmotion100` 上共测试 **144 局**，均以防守挑球开局。左手持拍方和右手持拍方各先接 72 局。

| 指标 | 结果 |
| --- | ---: |
| 平均每局过网 | 4.65 次 |
| 结束时双方站稳 | 114 局 |
| 过网至少 8 次且双方站稳 | 23 局 |
| 完整双脚跳杀 | 91 次 |

双方共享策略参数，选落点时会考虑对方能否接到球。这组结果衡量特定开局下的连续对练能力，尚未验证竞技胜率或实机表现。[查看逐拍数据与稳定性判据](FINAL.md#展示与实测)

## 快速开始

**仅用源码**即可测试球拍碰撞、羽毛球飞行和全身控制逻辑。**运行双机策略**需另备完整的 `最终模型/` 目录。仓库未发布预训练权重、原始比赛视频或训练数据。

### 安装

以下命令已在 Linux x86-64 和 Python 3.13 下验证。请先安装 Git、uv、支持 OpenMP 的 C++17 编译器和 Eigen 3 头文件。Ubuntu 对应的编译依赖为 `g++` 和 `libeigen3-dev`。

从空的工作目录开始。`uv.lock` 通过相对路径引用 `../mjlab_research`，两个仓库需要放在同一父目录。

```bash
git clone https://github.com/Lzqlzq123123/g1-badminton.git
git clone https://github.com/HybridRobotics/mjlab_research.git
git -C mjlab_research checkout --detach 379c55e88b1dec73f93943e524a879b2ebbf45c5
cd g1-badminton
uv sync --locked --python 3.13 --group dev
```

### 运行检查

在仓库根目录运行以下测试，无需 GPU。测试会检查加快挥拍能否提高出球速度，以及球头偏离拍面时能否正确判定漏接。

```bash
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl .venv/bin/python -m pytest -q \
  tests/test_badminton_physics.py \
  tests/test_badminton_video_flight.py \
  tests/test_badminton_g1_cycle.py
```

这三个测试文件在上述环境中的预期结果为 `338 passed`。

## 复现对打

以下示例假设本地已有完整的 `../最终模型/` 目录，其中包含 `bundle.json` 和清单中的 105 个文件。如果存放位置不同，修改 `MODEL` 即可。请在同一个 Bash 终端中执行复现和[视频导出](#导出视频)命令。

```bash
MODEL="../最终模型"
OUT="$(mktemp -d)"
CLI=supermimic.badminton.g1_cycle_bundle
echo "$OUT"

.venv/bin/python -m "$CLI" check "$MODEL"
.venv/bin/python -m "$CLI" run "$MODEL" "$OUT" fight87b --workers 1
```

`check` 校验模型文件，`run` 从固定开局（种子 `914135798`）重新仿真。仿真结束后，程序比较计分结果和初始状态、电机指令、球路等七组数据的摘要。匹配时终端显示 `fight87b exact`。硬件或求解器版本差异可能影响逐位一致性。

- `$OUT/fight87b.check.json` 记录校验结果。
- `$OUT/fight87b/metrics.json` 记录触球、过网、结束原因与得分。
- `$OUT/fight87b/pair.npz` 保存双方状态和球的轨迹，供渲染与分析使用。

### 更换开局

```bash
.venv/bin/python -m "$CLI" play "$MODEL" "$OUT/new" fight87b \
  --seed 914135799 --duration 32
```

`--duration` 是仿真时限。球落地或机器人摔倒都会提前结束回合。本次验证中，新开局持续约 4 秒，球过网两次后红方摔倒。此时 `$OUT/new/metrics.json` 中的 `fault` 为 `fall`。

如需自定义来球，可追加 `--opening X Y Z VX VY VZ` 指定球的初始位置（米）和速度（米/秒）。再次运行时请换一个尚未创建的输出目录。

## 导出视频

仿真默认保存数值结果。要生成 MP4，请先完成上面的精选回合复现，并准备支持 OpenGL 4.3 的 EGL 环境、带 `libx264` 的 FFmpeg 和字体。Ubuntu 字体包为 `fonts-noto-cjk` 和 `fonts-dejavu-core`。

```bash
uv pip install --python .venv/bin/python moderngl glcontext
MUJOCO_GL=egl .venv/bin/python -m supermimic.badminton.g1_cycle_film \
  --source "$OUT/fight87b" --out "$OUT/rally.mp4" \
  --width 1280 --fps 30 --aa 2 --close 12 --more-close 7 --rate 0.4
```

打开 `$OUT/rally.mp4` 可查看 720p、30 帧/秒的全场对打。视频在原速回合后依次慢放第 12 拍和第 7 拍。调整 `--close`、`--more-close` 选择其他拍次，使用 `--rate` 改变慢放速度。

## 控制架构

项目在 SuperMimic 的基础上结合了教师–学生蒸馏、全身反馈控制和残差强化学习。控制器从仿真器获取三维球位、换拍事件和机器人自身状态。推理时无需比赛视频、未来击球表或教师关节轨迹。当前尚未接入相机 RGB 图像。

1. **[观测](src/supermimic/badminton/g1_cycle_sensor.py)与[决策](src/supermimic/badminton/g1_cycle_forecast.py)**　以 100 Hz 采样球位，模拟 20 ms 延迟和 3% 丢点率，每轴噪声标准差为 2.5 mm。策略根据观测估计到球时间，选择击球点、步法和回球方向。
2. **[全身动作蒸馏](src/supermimic/badminton/g1_cycle_library.py)**　通过逆动力学和轨迹优化构建教师动作。36 个动作专家从 585 个目标中学习准备、移动、击球与恢复阶段的关节参考和反馈矩阵。
3. **[残差 PPO](src/supermimic/badminton/g1_cycle_rl.py) 与[手腕控制](src/supermimic/badminton/g1_cycle_wrist.py)**　PPO 在 MuJoCo Warp 中按持拍侧分批训练，每批 4,096 个单机环境。执行时全身反馈以 100 Hz 更新，PPO 以 25 Hz 输出 29 个关节的修正量。临近触球时，手腕控制器进一步调整拍面。
4. **[双机仿真](src/supermimic/badminton/g1_cycle_match.py)**　两台 G1 在原生 MuJoCo 中独立执行控制，物理步长为 0.5 ms。拍面接触、重力和空气阻力决定球路，系统按 13.40 m × 5.18 m 的单打边界判定落点。

## 相关文档

- [模型结构与复核](FINAL.md) · [训练方法与实验记录](CYCLE.md) · [仿真源码](src/supermimic/badminton) · [测试](tests)
- [视频引导模仿与早期对抗](REPORT.md) · [教师与学生联合训练](BRIDGE.md) · [基础对练](BADMINTON.md) · [全场移动](FULLCOURT.md) · [跳杀训练](POWER_RL.md)

历史实验使用各自的动作库、权重和数据。重新训练需要另备相应数据，MuJoCo Warp 并行训练还需要兼容的 NVIDIA GPU。离线视频提取使用 OpenCV、PyAV、Ultralytics 及 YOLO11s-Pose 和 TrackNetV3 权重。

## 来源与许可

本项目基于 [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) 扩展，使用 [mjlab_research](https://github.com/HybridRobotics/mjlab_research)。代码采用 [Apache-2.0 许可证](LICENSE)。外部数据、模型和依赖遵循各自的许可条款。[上游项目说明](SUPERMIMIC.md)

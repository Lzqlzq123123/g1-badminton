> 历史实验记录。安装方式见 [项目首页](README.md)。命令中的本地模型、数据、视频与日志需另行准备。

# 宇树 G1 双机羽毛球

[两台 G1 的移动全场训练、录像数据和选手风格检验](FULLCOURT.md)

## 冻结权重后的连续对打

持拍侧合作对练原速录像（本地文件 `../林丹对李宗伟_G1连续对打.mp4`） 记录了一次随机喂球后的 60.00 秒。双方交替有效触拍 78 次，实际回球过网 77 次。较宽落点原速录像（本地文件 `../两台G1_选手风格_落点对练.mp4`） 持续 30.00 秒，实际回球过网 40 次。左侧为林丹风格，右侧为李宗伟风格。右上角为实际飞行轨迹的局部俯视图，底部显示当拍模型选择。

| 练习 | 独立发球种子 | 打满 30 秒 | 每局回球过网范围 | 中位数 | 跌倒局数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 持拍侧合作对练 | 9801–9806 | 5/6 | 37–38 | 37.5 | 1 |
| 较宽落点对练 | 9702–9707 | 2/6 | 2–40 | 25 | 4 |

两批均事先指定六个发球种子，每个种子只发一次。录像取自每种练习中第一组打满 30 秒的独立发球。合作录像将同一发球重跑至 60 秒上限，逐拍记录与独立评测的前 30 秒一致。落点录像保留完整 30 秒。另一次 60 秒上限的合作试跑在 25.33 秒、31 次过网后落地。较宽落点练习另有一次在首拍后结束的试跑。每局保留自然终止原因。合作评测（本地文件 `rally_results/styled_sustained_30s.json`） · 落点评测（本地文件 `rally_results/athletes_final_30s.json`） · 长局逐拍记录（本地文件 `rally_results/styled_long_9801.json`）

在合作评测里，模型选择挑球时，球头实际过网高度平均 2.12 m，选择下压时平均 1.83 m。较宽落点评测中，从本方触球到对手实际接到为止，直线选择的横向位移平均 0.05 m，斜线选择平均 0.11 m。G1 主要在距网 2.45 m 处双脚支撑，回球落点收在双臂可及的范围。两台机器共用物理求解器和底层挥拍模型，各自的学生模型分别加载。当前在线尝试多组动作的求解耗时大于仿真时间，导出录像按仿真原速播放。策略与实测球路图（本地文件 `rally_results/两位选手的策略与实测球路.png`）

## 观看与复现

两台自由基座的宇树 G1 共用一个 MuJoCo 物理世界。近端的林丹风格模型使用左臂，远端的李宗伟风格模型使用右臂。每局开头随机喂一只球。每个 0.5 ms 物理步由电机关节目标驱动，拍面、拍杆、身体、地面和球网都能产生真实的仿真接触。控制器会在独立的预测世界里试挥，现场回球由拍面运动和求解器算出的冲量产生。

从本机项目目录运行下面的命令。训练权重、评测和视频位于仓库上一级。在桌面上加上 `--viewer` 可以打开原生窗口，`--video` 将实测状态导出为原速 MP4。独立评测、交互窗口和录像使用相同的比赛实现。

```bash
cd '.'
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl uv run --frozen \
  src/supermimic/scripts/play.py SuperMimic-Badminton-Cooperative-G1 \
  --profiles ../checkpoints/athletes_aligned --exchange sustained --seed 9801 --seconds 60 \
  --report ../rally_results/new_match.json --video ../new_match.mp4
```

```bash
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 uv run --frozen \
  python -m supermimic.scripts.cooperative_badminton evaluate \
  --profiles ../checkpoints/athletes_aligned --exchange sustained --seeds 9801..9806 --seconds 30 \
  --jobs 3 --workers 5 --report ../rally_results/new_evaluation.json
```

## 两个模型怎样处理同一来球

每个选手有独立的战术学生模型和动作参数。输入包括来球到达可击位置时的高度、持拍侧、速度，以及从上一拍的实际飞行估计的拍型和线路。接球侧能观察球，双方的策略意图彼此不可见。每拍联合采样 7 类回球和 3 类线路，再由自己的动作参数改变引拍幅度、肩肘姿势、非持拍手和双膝准备姿势。合作练习 `sustained` 将三个方向映射到持拍侧 11 厘米宽的接球区，适合评估长回合。`--exchange placement` 将线路目标间距放宽至最多 27 厘米，采用较宽的双脚支撑并用踝关节电机调整倾斜。两种练习都由拍面碰撞产生实际线路。

两份战术教师分别统计两位球员在正式比赛中的正手、反手、头顶击球、击球类型和方向。部分网前球有额外的触球高度标签。对于同一回合内重叠的三拍、五拍组合，按已公布的首拍时间去重，无法对齐的内部转移保守计数。击球统计只列出使用最多的六个大类，训练为未列出的类别保留概率质量，使用已公布的击球高度、得失分动作和第六名频数估计。报告将估计量与实际带标签的球数分列。两份紧凑分类器通过最小化各自教师到学生的 KL 散度训练。

两场真实转播按场地两端、球衣和局数核对身份后，各自提取 COCO 17 点。身体尺度归一化后计算持拍侧腕速、引拍幅度、肘屈伸的时序、另一只手高度和膝屈伸。两侧摄影距离等权，各段靠后的约 20% 动作窗口留作评测。全英赛另按比赛标注的实际视频秒数对齐持拍侧腕速峰，为有至少两个独立回合的拍型拟合附加动作参数。横向转播、遮挡和拍头细节限制了三维动作还原精度。

底层使用从 16 组仿真发球、220 次成功过网击球拟合的共享挥拍模型。它根据预计触球的位置、来速和持拍臂关节角给出初值。每台机器在触球前用实际刚体和拍面柔顺接触检验多组关节命令，优化落到对方可接范围时的位置、速度和过网高度。足部靠接触承重，关节驱动保持平衡。落地、违规触球、未合法越网或跌倒即终止，喂球过网不计为回球。

### 同一发球与相同电机指令的碰撞对照

在种子 301 的同一发球上记录两台机器人实际发出的电机指令，在两份相同初始状态上逐步施加相同的指令。唯一的实验变量是接球侧线床的碰撞开关。保留拍面碰撞时，参考触球后 12 ms 的纵向球速为 +9.78 m/s，关闭该碰撞时为 −4.37 m/s，整个对照中回球过网次数从 1 降到 0。该对照仅用于检查物理因果关系，比赛入口始终在线根据球状态生成控制。原始速度、发球与指令校验值（本地文件 `rally_results/sustained_contact_ablation.json`）

### 同一来球与留出的真人比赛

以下概率由两份冻结模型在同一输入上计算。设置为正手接球、较低触球高度、上一拍为直线下压。数值代表模型对回球的选择概率。

| 回球选择 | 林丹风格 | 李宗伟风格 |
| --- | ---: | ---: |
| 挡球 | 52.6% | 31.8% |
| 挑球 | 26.2% | 20.8% |
| 吊球 | 2.9% | 14.7% |

把同一探针的对手来球改为斜线下压，林丹模型挡球概率变为 44.6%，李宗伟模型变为 54.5%。再改为中路网前来球，两者选择挑球的概率分别为 53.8% 和 29.1%。

对两位球员分别有 946、1,016 拍带击球侧及线路的训练计数。林丹有 63 个能还原前后拍的观测和 267 个带高度标签的击球，李宗伟分别有 56 个和 264 个。这些标签有重叠。18 个动作窗口还在全英赛完整录像上对齐到了特定拍型和本人，覆盖林丹的挡、挑、网前、下压，以及李宗伟的挑和下压。两段转播中保留下来的 1,455 个双人骨架画面还提供覆盖面更广的准备动作信息。

| 真人留出场次 | 带拍型和线路的击球 | 可判断前后拍的观测 | 本人模型组合对数损失 | 交换模型后的损失 |
| --- | ---: | ---: | ---: | ---: |
| 林丹对陶菲克 | 324 | 28 | 2.76 | 1.81 |
| 李宗伟对苏吉亚托 | 391 | 10 | 2.14 | 2.38 |

对数损失越低，策略赋予真人实际回应的概率越大。李宗伟这一小组留出样本上，本人模型平均给出了更高的概率。林丹对陶菲克的组合上，李宗伟模型反而更接近。这个原型能用于分析具体来球的处理偏好，跨对手的风格识别仍有明显误差。准备动作的量化比较使用二维投影。转播不能提供握拍和手指发力的直接测量。战术与视频留出统计（本地文件 `athletes_aligned/imitation_validation.json`）

### 仿真关节与真人动作的直接比较

另取两组发球，在落点练习里各对打 12 秒。把 G1 肩、肘、腕、髋、膝、踝的真实仿真关节位置投影到俯角 18° 的端线视角，按 12.5 Hz 采样。使用与转播相同的躯干尺度、持拍侧和腕速峰值筛选方法，得到林丹风格 21 个、李宗伟风格 23 个仿真动作窗口。对照取自相同两场转播中按时间留出的动作窗口，分别有 15 个和 16 个。

| 持拍腕峰速中位数（躯干长度/秒） | 机器人 | 本人转播 |
| --- | ---: | ---: |
| 林丹风格 | 2.48 | 3.63 |
| 李宗伟风格 | 3.06 | 4.03 |

这段样本中，两台 G1 都比对应的真人慢。李宗伟风格的腕速和挥臂行程更大，这一顺序也出现在真人样本里。林丹风格的投影肘屈曲中位数约 13°，对应真人约 26°。李宗伟风格的膝屈曲约 9°，对应真人约 27°。因此肢体形态、全身步法和发力幅度仍有明显差距。这里比较的是单目投影下的分布，比赛视频和 G1 摄像机的空间标定也有误差。完整动作对比（本地文件 `rally_results/motion_comparison.json`）

## 训练素材

| 用途 | 来源 |
| --- | --- |
| 两位选手的动作与持拍侧 | [伦敦奥运会男单决赛，09:00–15:00](https://www.youtube.com/watch?v=ytjD4f_I0sc&t=540s) 与 [BWF 2018 全英赛四分之一决赛，12:00–16:00 及带标注时刻](https://www.youtube.com/watch?v=NVluiq7hLg8&t=720s) |
| 战术训练 | GGAB 分析员标注的 [2011 世锦赛决赛](https://www.getgoodatbadminton.com/matches/lee-chong-wei-vs-lin-dan-2011-08-14) 与 [2018 全英赛四分之一决赛](https://www.getgoodatbadminton.com/matches/lin-dan-vs-lee-chong-wei-2018-03-16) |
| 战术留出评测 | [林丹对陶菲克](https://www.getgoodatbadminton.com/matches/taufik-hidayat-vs-lin-dan-2012-03-09) 与 [李宗伟对苏吉亚托](https://www.getgoodatbadminton.com/matches/lee-chong-wei-vs-tommy-sugiarto-2018-06-30) |

素材来源与 SHA-256（本地文件 `athlete_data/sources.json`） 可用于核对下载版本。本机的 `../athlete_data/source/` 保留原始录像、四场标注的网页快照和 YOLO11s-pose 权重。`../athlete_data/` 中的 NumPy 文件保留按球员命名的骨架、时间戳和经核对的拍型动作。利用已保存的原始素材可重新训练。

```bash
PYTHONPATH="$PWD/src" python \
  src/supermimic/scripts/extract_badminton_pose.py --data ../athlete_data
PYTHONPATH="$PWD/src" python \
  src/supermimic/scripts/extract_badminton_pose.py --data ../athlete_data --tagged-match
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 uv run --frozen \
  python -m supermimic.scripts.train_badminton_styles \
  --data ../athlete_data --output ../checkpoints/retrained_athletes
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 uv run --frozen \
  src/supermimic/scripts/train.py SuperMimic-Badminton-Cooperative-G1 \
  --seconds 11 --seeds 20..27,42..49 --jobs 2 --workers 5 \
  --model ../checkpoints/retrained_stroke.npz
```

## 初版 PPO 单机与双机实验

两台 29 自由度 G1 各持一支右手拍。每个控制周期，两侧分别用同一策略读取本机的关节状态、球的位置和速度、羽毛朝向、拍心位置、拍面方向和拍速，输出 29 个关节位置目标。羽毛球在同一个物理世界连续飞行，拍面与球头接触产生的冲量决定下一拍的球路。

本版沿用 SuperMimic 的训练和可视化入口、配套 mjlab 的 G1 资产、驱动器和动作尺度。羽毛球任务使用 PPO 从物理交互训练，初始策略无需动作片段。原论文的可微世界模型和动作跟踪权重用于原有跟踪任务；本版的羽毛球权重由接球任务单独训练。[SuperMimic 官方仓库](https://github.com/HybridRobotics/supermimic)

### PPO 运行

本机工作目录为 `.`，配套仓库在同级的 `mjlab_research`。下列命令从工作目录运行。训练指标和权重保存在 `logs/rsl_rl/`。

```bash
cd '.'
uv sync --frozen
uv run --frozen src/supermimic/scripts/play.py SuperMimic-Badminton-Rally-G1 \
  --agent zero --num-envs 1 --viewer native
```

`zero` 把关节目标固定在准备姿态，可检查场地和来球。查看学到的动作时，使用以下命令加载本机已评测的双机权重。将其路径换成 `latest` 可以查看最近一次训练的末次权重。

```bash
uv run --frozen src/supermimic/scripts/play.py SuperMimic-Badminton-Rally-G1 \
  --checkpoint-file ../checkpoints/g1_rally.pt --num-envs 1 --viewer native
```

先训练单机接球。训练发球混合对场来球和近身短球，近身球占一半，帮助早期策略获得真实触球样本。下例限定迭代次数，可按需要调整。

```bash
uv run --frozen src/supermimic/scripts/train.py SuperMimic-Badminton-Receive-G1 \
  --gpu-ids '[0]' --env.scene.num-envs 128 --agent.max-iterations 300
```

双机训练可以从单机权重初始化。两个玩家共享同一个网络。开球后，球在每次过网后由另一方接，连续的物理子步接触只记一拍。击球、实际过网和对方接到回球分别提供反馈。球合法过网后，离另一台 G1 的拍心越近，合作奖励越高，每一拍只奖励比先前更接近的部分。轮到对方接球期间，策略还会因本机身体倾斜和转动过快受到惩罚，帮助 G1 在挥拍后恢复平衡。落地、身体触球、未越过网顶或机器人跌倒会结束回合。

```bash
uv run --frozen src/supermimic/scripts/train.py SuperMimic-Badminton-Rally-G1 \
  --gpu-ids '[0]' --env.scene.num-envs 64 --agent.max-iterations 300 \
  --agent.init-checkpoint ../checkpoints/g1_receive.pt
```

独立评测固定权重，所有球都从对场发出，以实际触球、实际过网和界内落地分项计数。单机评测可使用接球任务名及对应权重。

```bash
uv run --frozen src/supermimic/scripts/evaluate_badminton.py SuperMimic-Badminton-Rally-G1 \
  --checkpoint ../checkpoints/g1_rally.pt --seed 1607 --episodes 128 --courts 64
```

### 初版 PPO 实测

下表是固定权重后的一轮独立评测。随机种子为 1607，每项从对场喂 128 个球，用 64 块并行场地运行。每格按发球回合计数。双机权重选自校准动力学后的训练，在单独的种子 811 上按过网次数选择，同分时按触拍次数选择。

| 任务 | 至少一次有效触拍 | 至少一次回球过网 | 回球过网后界内落地 | 双方先后触拍 |
| --- | ---: | ---: | ---: | ---: |
| 单机接球 | 46 / 128 | 19 / 128 | 0 / 128 | — |
| 双机合作 | 40 / 128 | 16 / 128 | 0 / 128 | 0 / 128 |

喂球本身不计分。初版 PPO 在该评测中最长是一次回球过网。另一次对照固定两台机器人的初始状态和球的位置，只给球增加 1 m/s 的横向速度，96 个场景中接球方的关节指令全部发生变化。下方录像选自该批 96 次闭环仿真，显示一次回球过网，随后一台 G1 失去平衡。按 0.5 倍速播放，黄圈标出球头。查看实测录像（本地文件 `../G1双机击球实测.mp4`） · 查看场地（本地文件 `../G1羽毛球场.png`）

## 动力学与校验

| 部件 | 本版模型 |
| --- | --- |
| 羽毛球 | 5 g 自由刚体，球头碰撞半径 13 mm。阻力随相对气速的平方变化，空气密度 1.20 kg/m³。等效受力面在质心后方，气动力也会产生转矩。 |
| 球拍 | 85 g 刚性拍杆与拍头，安装在任务指定的 G1 持拍腕。椭圆形拍面长 270 mm、宽 202 mm，通过柔顺接触近似线床回弹。 |
| 球场 | 单打边线长 13.40 m、宽 5.18 m。球网用高 1.524 m、厚 10 mm 的刚性挡面近似。 |
| 时间 | 每 0.5 ms 推进一次物理，PPO 每 20 ms 更新一次策略，闭环对打按预计触球时刻重规划。即便两次决策之间完成碰撞，也能记录这次击球。 |

本机 MuJoCo 自由落体试验测得终端速度 6.70 m/s，水平发射试验测得气动特征长度 4.58 m。用于设定阻力的文献参考值分别为 6.7 m/s 和 4.6 m。这两项检查验证了模型在该标定条件下的自由飞行。回归测试另外覆盖 28 m/s 正中击球、挥空、相同来球下改变挥速、CPU 和 GPU 实际接触，以及双机交替计分。[Cohen 等，《The physics of badminton》](https://doi.org/10.1088/1367-2630/17/6/063001)

为检查羽毛裙的角阻尼，另取上述文献中的两组出球速度和俯仰角速度（18.6 m/s、206 rad/s 和 10.4 m/s、28 rad/s），使球在初始时羽毛朝前。两组仿真分别从 160 ms、220 ms 起的 100 ms 观察窗内，球头指向与质心速度方向的夹角均小于 20°。这项检查只验证翻转后能衰减并稳定，首次翻转的精确时间仍需标定。

当前简化包括仅球头参与碰撞、用集中受力面近似羽毛裙、刚性球网和等效线床。球拍安装角、拍面回弹和偏心击球响应属于原型参数。要匹配某支实物球拍，可用已知入射速度的正中及偏心击球录像，分别标定出球速度、角度和飞行时间。

```bash
env -u PYTHONPATH uv run --frozen pytest -q tests/test_badminton_physics.py tests/test_badminton_task.py
```

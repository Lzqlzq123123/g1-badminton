> 历史实验记录。安装方式见 [项目首页](README.md)。命令中的本地模型、数据、视频与日志需另行准备。

# 双 G1 羽毛球强化学习

## 2026-12-05 接回球修正与第 465 轮实验

新增的 `--ground-contact geometric` 仅作用于真实首拍之后、正在接球的地面挥拍。它按实测身体姿态与短时骨盆位移修正预计触拍位置，保留原有驱拍速度，每个关节的净修正最多 0.175 弧度。球仍由实际拍面碰撞和 MuJoCo 气动力推进。控制设置会随双选手导出和恢复检查点保存，独立评测按各个模型分别恢复。

正式续训从第 401 轮开始，在 1,024 个球场完成 64 轮 PPO，新增 4,194,304 个环境步、8,388,608 个机器人控制步和 6,291,456 个当前策略学习样本，训练循环耗时 382.04 秒。第 465 轮保留为实验检查点，尚无证据表明它整体优于第 401 轮。一次先行实验因接触修正投影可能超限而中止；其权重已删除，26 个完成迭代及删除校验记录单独保留，没有继承进入第 465 轮。正式训练记录（本地文件 `return_contact_20261205/training_summary.json`） · 限幅复核（本地文件 `audit/summary.json`）

下面三组使用同样的 1,024 个物理对打开局、腿部增益与确定性策略动作，并核对球、双机姿态、速度和策略输入指纹。关闭成功开局复习。

| 对打指标 | 401 原控制 | 401 加接回修正 | 465 加接回修正 |
| --- | --- | --- | --- |
| 双方实际触拍的局数 | 18 | 28 | 23 |
| 双方均合法过网的局数 | 8 | 9 | 12 |
| 三拍及以上 | 0 | 0 | 0 |
| 最长拍数 | 2 | 2 | 2 |

只改接球控制的二拍率增加 0.98 个百分点，配对 95% 区间为 +0.29 至 +1.66 个百分点。在相同修正控制器下，PPO 续训的二拍率变化为 −0.49 个百分点，区间为 −1.46 至 +0.59；双方合法过网变化为 +0.29 个百分点，区间为 −0.39 至 +0.98。尚不能确认本轮 PPO 带来了对打提升，也尚未达到连续对拉。分离控制器与训练收益（本地文件 `return_contact_20261205/learning_ablation.json`）

在 1,024 个指定落点测试中，第 401 与 465 轮合法首落分别为 133、127，目标 0.75 米内分别为 7、8，没有明确改善。四种独立四角初态、合计八个机器人任务中，两代稳定到点均为 5/8，摔倒均为 1/8，防滑奔跑均未通过。上层按地板落点奖励、挥拍先验按空中接球位置计算的偏差仍待解决。完整留出结果（本地文件 `heldout/summary.json`） · 实测击点与落点（本地文件 `heldout/actual_contacts_and_landings.png`） · 原速对打对照（本地文件 `duel/court_140.mp4`） · 四角足底记录（本地文件 `run/court_3.json`）

复现这次评测可运行下列命令，输出目录应使用新名字。该视频按训练前的最长回合选定固定开局，展示同球比较，不代表平均成功率。

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python \
  -m supermimic.badminton.mixed_eval \
  --players ../checkpoints/g1_selfplay_league/return_contact_20261205 \
  --compare-players ../checkpoints/g1_selfplay_league/env100k_20261203 \
  --mode run placement duel --points 1024 --run-points 4 --courts 256 --video \
  --seed 928031 --out ../rally_results/return_contact_reproduced
```

观看跳杀接防、全场连续对拉与步伐训练（本地文件 `../G1羽毛球_跳杀接防与全场对拉.mp4`）

近场 G1 左手持拍，远场 G1 右手持拍。每台机器人由 29 个关节驱动，骨盆自由浮动。单打场长 13.40 米、宽 5.18 米，网中央高 1.524 米。每一分只在初始化时设置来球。之后 MuJoCo 独立积分球的平移、旋转、空气阻力和碰撞，拍弦与球托真实接触才能产生击球。计数器在物理子步更新。

## 并行跑动、落点与对抗联合训练

混合课程使用 1,024 个独立物理球场，同时控制 2,048 台 G1。其中 384 场练随机起点到全场目标的加速、转向和制动，384 场练不同接球位置和指定出球落点，256 场练双机对抗。两个选手各自的同一套 PPO 网络接收三类经验，输出腿、腰、臂关节修正与逐拍战术选择。HOMIE 基础步态网络固定，腿部修正的探索增益单独提高到 2，跑动任务另乘 1.25。动作仍通过关节驱动器与地面接触作用于自由基座。

跑动目标在每趟开始时抽取，训练最长持续 6 秒。机器人在目标 0.45 米内、水平速度不超过 0.8 米/秒并连续保持直立 0.1 秒，再有脚着地，才算到点。途中奖励朝目标的实际位移、与距离匹配的移动速度，以及前进时交替单脚承重之间的腾空。额外速度和换脚奖励要求刷新本趟离目标最近的距离。两侧都到点或有一侧倒地时重开该场。

击球场随机抽取接球位置、机器人起点和对面目标落点。目标坐标显式输入策略与价值网络。落点奖励要求指定接球人发生一次真实拍面接触，球合法越网并落入对面场内，然后按落点误差计分。比赛场继续使用胜负、合法回球与历史对手，实际成功的开局可再次抽取。羽球仅在一分开始时初始化，后续自由飞行和碰撞由物理仿真计算。

本次已从第 268 代训练至第 396 代，模型继承路径新增 16,777,216 个双机合计的机器人控制步，其中 12,582,912 个为当前策略的 PPO 样本。其余控制步属于冻结历史对手。模型累计继承 40,034,304 个控制步。初步运行和停止时未纳入检查点的更新另外记录。第 288 代保存后修复了往返重复领取速度奖励的问题，再恢复训练至第 396 代。三类课程分别完成 12,300、42,964、28,399 个物理回合。训练步数、两个阶段、源码与权重校验值均可查阅。训练记录（本地文件 `mixed_20261203/training_summary.json`）

第 401 轮基线已额外完成用户指定的 100,000 个双机球场环境步。第 465 轮实验结果见上。以下命令从第 465 轮实验检查点续训，输出到新的目录；这不表示该检查点已经优于基线。

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python \
  -m supermimic.badminton.league_ppo --mixed-curriculum --skip-evaluation \
  --resume ../checkpoints/g1_selfplay_league/return_contact_20261205/resume.pt \
  --courts 1024 --horizon 64 --iterations 64 --generation 32 \
  --gamma .995 --gae-lambda .97 --leg-gain 2 --point-seconds 8 --minibatch 4096 \
  --seed 120312 --out ../checkpoints/g1_selfplay_league/mixed_continued \
  --report ../rally_results/mixed_continued/training
```

独立比较会关闭成功开局复习，并核对每组两套模型所见的双机器人姿态、速度、球状态与目标坐标完全相同。下面同时比较四个固定方向的中场跑位、1,024 个随机多位置击球开局和 1,024 个随机对打开局。两套权重均使用腿部增益 2。输出的四角跑动结果只有四种独立初始状态。

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python \
  -m supermimic.badminton.mixed_eval \
  --players ../checkpoints/g1_selfplay_league/mixed_20261203 \
  --compare-players ../checkpoints/g1_selfplay_league/turn_running_split \
  --mode run placement duel --points 1024 --run-points 4 --courts 256 --video \
  --out ../rally_results/mixed_20261203/heldout
```

第 396 代与第 268 代使用同一执行增益的留出结果如下。四角跑位每角各两台机器人，共八个任务，三类测试均逐场核对物理初态。四角测试在相同初态重复两次，接触仿真仍有小幅波动，因此到点数量给出两次范围。

| 测量 | 训练前 | 训练后 |
| --- | --- | --- |
| 四角任务稳定到点，两次重复 | 2–3/8 | 5/8 |
| 四角任务终点平均距离误差，两次重复 | 约 1.5 米 | 0.37–0.38 米 |
| 四角任务摔倒 | 2/8 | 1/8 |
| 1,024 个落点练习的首拍触球 | 392 | 417 |
| 落点练习首拍合法落入对场 | 128 | 144 |
| 落点练习进入指定目标 0.75 米内 | 6 | 12 |
| 1,024 个对打开局双方都触拍 | 20 | 18 |
| 对打双方都合法过网 | 8 | 9 |
| 对打最长拍数 | 2 | 3 |

共同完成合法首拍落地的 97 个配对开局中，训练后平均误差增加 0.056 米，配对区间为 −0.077 至 +0.187 米，落点精度尚无明确改善。新版对打的 1,024 分中，609 分无人触拍、397 分一拍、17 分两拍、1 分三拍。固定四角的腾空换脚还存在支撑脚滑动，持续跑步尚未通过防滑复核。完整留出统计（本地文件 `heldout/summary.json`） · 四角跑位原速对照（本地文件 `run/four_corners.mp4`）

## 转身追球与跑步验证

原控制器给近侧和远侧指定固定朝向。新版根据实际来球预测接触位置，距离较远时转髋追球，接近击球时恢复持拍侧所需的朝向。原生分阶段控制还会在大角度转身时缩短平移步幅，身体对准来球路线后再加速。原生实战使用下列命令可观察这种步法。每分由机器人真实发球，得分方发下一分。

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python \
  -m supermimic.badminton.duel_set --state ../rally_results/native_duel/state.npz \
  --reception ../rally_results/native_duel_reception/reception.npz \
  --turning ../rally_results/native_turn_pursuit/staged.json \
  --seed 905611 --points 59 --seconds 45 --workers 2 --out ../rally_results/native_turn_pursuit/reproduced_game
```

这组原生控制器从 0∶0 打完一局，林丹侧 19∶21 李宗伟侧。40 分共触拍 104 次，96 次在单打宽度内越网，最长一分是第 3 分，打了 6 拍、5.91 秒。有 25 分在两拍后结束，1 分发生跌倒。按双脚离地和交替承重检测，全局持续跑步为 0 段。完整原速录像（本地文件 `staged_game/consecutive_points.mp4`） · 逐分、逐拍与足底记录（本地文件 `staged_game/consecutive_points.json`）

相同的 24 个真实发球中，接球过程中转髋至少 45° 且全分未倒的分数从 5 增到 20，第三拍合法过网从 8 分变为 7 分，摔倒从 1 分变为 0 分。在另一组 16 个中场准备的四角喂球中，原版击中前场 8/8、后场 2/8，分阶段转向版击中前场 6/8、后场 0/8。这个测试里两台 G1 先实际走到各自中场，球发出后由球拍接触、重力及气动力决定后续轨迹。24 个配对发球（本地文件 `native_turn_pursuit/comparison.json`） · 四角追球测试（本地文件 `corners/points.jsonl`）

全身 PPO 的转向续训比较了四个分支，新增 6,782,976 个双机合计的单机器人控制步。其中混合回位分支继承 1,769,472 步的转身训练，再训练 884,736 步。这个模型在 1,024 个相同新开局中，合法过网从 186 增至 199 次，双方都触球的局数从 33 变为 30 个，至少一方摔倒的局数从 12 降到 6。动作检验区分实际骨盆转角、横移与前向奔跑。单分未摔且至少转过 45° 的选手记录从 134 增至 198，持续 0.2 秒向前高速移动的记录仍是零。可用 `league_ppo --only-eval --players ../checkpoints/g1_selfplay_league/turn_running_split` 加载两套独立运动员权重与对应控制设置。自博弈训练步数与权重（本地文件 `turn_running/training_lineage.json`） · GPU 转向实测（本地文件 `split_heldout/movement_summary.json`） · 原生骨盆、足底支撑与滑移测量（本地文件 `native_turn_audit/independent_gait_report.json`）

## 胜负驱动的双机自博弈

全身训练入口为 `SuperMimic-Badminton-SelfPlay-G1`。两位选手各有独立的 PPO 网络和优化器，每 20 毫秒读取机器人、羽球和对手状态，输出全身关节修正。选手还会为下一拍选择球种和场区。半数球场由双方当前策略对打，另两组各占四分之一，由一位当前选手迎战另一位的冻结历史版本。终局胜者得 6 分，负者扣 6 分，本方每次合法过网得 1 分。接近来球每拍最多得 0.12 分。无人碰到的开局喂球不产生胜者，漏接的接球方承担训练惩罚。

训练保存双侧都真正碰过球的开局和胜分中的击球决策。复用开局时只重置来球条件，之后双方重新看球、选点并实时控制。评估统一使用新开局，另外把一方固定为训练前版本，分别检验另一方能否多赢分。击球分布图里的空心圆表示开局后的首次碰拍，彩色点表示对手已经出手后的实际触拍位置。

在仓库目录运行以下命令，可从正式权重继续训练 160 轮，并将新权重和日志写入另一目录。检查点包含优化器、对手快照、用于复习的决策与开局。

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python -m supermimic.badminton.league_ppo \
  --resume ../checkpoints/g1_selfplay_league/env100k_20261203/resume.pt \
  --courts 512 --horizon 32 --iterations 160 --point-seconds 30 \
  --out ../checkpoints/g1_selfplay_league/continued --report ../rally_results/selfplay_league/continued
```

原生 MuJoCo 另有两套按选手分别更新的 REINFORCE 战术权重，控制出球区域与回位，底层用 G1 步态控制器及在线物理试挥。该实验与上述全身 PPO 分别保存。下列命令会从 0 比 0 开始打连续六分，每分由球拍实际发球，得分方发下一分，输出整段原速录像与逐拍记录。

```bash
env -u PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  -m supermimic.badminton.duel_set --state ../rally_results/native_duel/state.npz \
  --points 6 --seed 986341 --out ../rally_results/native_duel/reproduced_score_sequence
```

第 160 轮全身 PPO 在额外的 2,048 个未训练开局中共合法过网 383 次，其中 63 分双方都触拍，24 分双方都合法过网。单分上限为 30 秒，实测最长 3.58 秒。两台新模型对打时没有完成第三拍。冻结对手比较中，林丹侧的平均净得分变化为每个开局 −0.0034，李宗伟侧为 +0.0151。原生战术实验另外完成了 192 分对抗训练和 72 分从真实发球开始的接球训练。给上述录像命令添加 `--reception ../rally_results/native_duel_reception/reception.npz` 即可加载两侧新接球策略。相同起始种子的连续六分在原生战术版本中均为两拍，加入接球策略后有一分打到四拍。全身 PPO 真实击球点（本地文件 `analysis/actual_contacts.png`） · 独立冻结对手评测（本地文件 `analysis/paired_scores.json`） · 原生接球策略连续六分（本地文件 `score_sequence/consecutive_points.mp4`）

在另外预先固定的 32 个真实发球中，两组首两拍的位置与离拍速度完全一致。一组继续使用原接球控制，另一组从第三拍开始让双方使用学到的步法。两组各有 11 分触到第三拍，第三拍合法过网分别为 11 分和 8 分。种子 671828 下，原控制打到 4 拍，修改后 7 拍均合法过网。后一分两台 G1 的骨盆累计移动 4.37 米和 4.73 米，实测中位步长 0.34 米和 0.36 米。同球原速左右对照（本地文件 `rally_analysis/same_serve_comparison.mp4`） · 32 个开局的实际击球位置（本地文件 `rally_analysis/actual_contacts.png`）

用含接球策略的 `duel_set` 命令，设置 `--seed 905611 --points 59 --seconds 45`，可以重跑完整的一局。两侧在 20 平后打到 23 比 21，共 44 分、111 次触拍、103 次过网。录像按原速拼接每一分，从 0 比 0 开始，最后另附一秒比分牌。每分都通过球拍发球，得分侧继续发下一分。完整 21 分制录像（本地文件 `first_game/consecutive_points.mp4`） · 比赛统计（本地文件 `first_game/match_summary.json`）

## 三层控制

| 层级 | 训练信息 | 推理输出 |
| --- | --- | --- |
| 选手意图 | 林丹 2,233 拍，李宗伟 827 拍，另有真实击球线路的标注计数 | 根据双方站位和上一拍，预测七种球型、对方接球区域和击球线路 |
| 每拍动作 | 双机同场 PPO，根据过网、对手下一拍实际接回、空中击球、落地和姿态奖励更新 | 每次轮到接球时选定六个连续量，调整站位、时序、肘腕姿态和出球速度。保持至本次出手结束 |
| 全身控制 | G1 站走网络、地面挥拍教师蒸馏、物理跳起先验和全身 PPO 残差 | 每 20 毫秒读双方及羽球的最新状态，为每台 G1 的 29 个电机给出目标，同时调整行走命令和挥拍时相 |

角色共享全身编码器，各自拥有独立的球种和位置先验、战术修正头及关节控制修正头。地面挥拍学生用 12,288 组几何状态生成的 24,576 个教师示范训练。动作风格用持拍肘、非持拍肘、双膝屈曲和相对腕高五项观测拟合。训练用了林丹 256 个、李宗伟 287 个挥拍窗口。摄像机视角、遮挡和单目测量误差会影响这些量。

Fine-Badminton 新标注包含上下半场和球种，运动员归属通过比赛、比分、换边和发球次序核对。空间模型的九区标签取自对手下一拍的接球站位。独立留出整场、身份核对方法、样本清单及来源许可都保存在 `../checkpoints/athletes_intent_expanded/`。[Fine-Badminton 数据说明](https://doi.org/10.5281/zenodo.20292976)

## 重跑训练与评测

在本仓库目录使用已有虚拟环境。下面的第一个命令启动一组新训练，第二个命令读取已有权重，在独立来球上逐场评测。训练保存权重、优化器和累计控制步数。恢复时从新的物理回合开始采样。

```bash
env -u PYTHONPATH .venv/bin/python -m supermimic.scripts.train \
  SuperMimic-Badminton-Power-G1 --courts 512 --iterations 300

env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python -m supermimic.scripts.play \
  SuperMimic-Badminton-Power-G1 \
  --weights ../checkpoints/power_athletes_final/players_800.pt \
  --players ../checkpoints/power_players --residual-gain 0.25 \
  --skill rally --courts 160 --seed 794713 --seconds 30 \
  --report /tmp/g1-rally.json --video /tmp/g1-rally.mp4
```

评测只取每个场地的第一分，逐分记录实际击球数、合法过网数、球员移动距离、峰值速度、腾空击球和着地。录像选取同一分的连续真实状态。两台机器人每进行一次 20 毫秒控制，计为两个机器人控制步。

`--players` 让近、远两侧分别调用 `lin_dan.ts` 和 `lee_chong_wei.ts`。`--weights` 提供与导出清单匹配的仿真配置。两份 TorchScript 使用默认增益在 160 个场地实测共 45 次触拍、37 次合法过网。上面的 0.25 幅度命令实测 57 次触拍、48 次合法过网，最长 3 拍、3.38 秒。同一种子重复运行 GPU 接触仿真也会出现少量差异。默认幅度逐分数据（本地文件 `power_final_holdout/torchscript_794713.json`）　校准幅度实测录像（本地文件 `power_final_holdout/torchscript_quarter_794713.mp4`）　模型和观测协议（本地文件 `power_players/manifest.json`）

## 使用物理前瞻的移动对手

`continuation_match.py` 使用选手意图、由真实回合拟合的逐拍价值修正、地面挥拍模型、原生起跳选项和物理候选搜索。它独立评估候选球的净空及对手可达性，实际执行时持续读取当前物理球。此路线与双机 PPO 单次前向的指标分别保存。

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python -m supermimic.badminton.continuation_match \
  --seeds 98432 --seconds 30 --reach 0 --out /tmp/g1-open

env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python -m supermimic.badminton.continuation_match \
  --seeds 98433 --seconds 30 --reach 0.14 --out /tmp/g1-cooperative
```

`--reach 0` 允许全场选点，规划仍考虑对手机动可达性。`--reach 0.14` 将合作对练的目标限制在预计接球位置附近。物理步长、场地、碰撞和两台机器人的自由基座保持相同。

## 冻结权重的实测结果

第 800 轮权重对应这条训练分支累计 15,360,000 个机器人控制步。最后 320 轮在一张 RTX PRO 6000 上并行运行 512 个球场，共 1,024 台机器人，这一阶段增加 7,864,320 个机器人控制步。主训练将移动、起跳、下压、接球和地面对拉放在同一采样批次内。机动专项以 6 秒为一分的最长时间。对拉从一颗自由飞行的初始来球开始，一次失分即结束。

| 运行方式 | 条件 | 在仿真中实际发生的结果 |
| --- | --- | --- |
| 原生 MuJoCo，角色意图加逐拍物理前瞻 | 单打全场，目标可选全场，兼顾可接性。三次独立开球 | 98431 打了 18.263 秒、17 拍、16 次合法过网；98432 打满 30 秒、32 拍、32 次过网；99441 打了 14.250 秒、14 拍、14 次过网 |
| 同一开球延长至失分 | 98432，上限放宽到 60 秒，10 个规划工作线程。前 32 拍的触球位置、时刻、离拍速度与上行逐拍完全一致 | 最终 45.274 秒，50 拍、49 次合法过网，球落地结束。两侧各 25 拍，骨盆累计路程 15.51 和 20.02 米，前后活动跨度 1.11 和 1.45 米。全程有 43,612 个地面物理候选用于前瞻。45 秒原速整分（本地文件 `native_continuation_60s/98432.mp4`）　逐拍记录（本地文件 `native_continuation_60s/98432.json`） |
| 原生 MuJoCo，额外预演对手回球 | 单打全场，无落点范围限制，开球 98441 | 打满 30 秒，31 拍、31 次合法过网。双方分别移动 11.33 米和 12.64 米，实局均在地面回球。此配置的独立录像（本地文件 `native_continuation_r2/98441.mp4`） |
| 全身 PPO，单次前向 | 第 800 轮，320 个独立随机开球 | 99 分至少一拍，4 分双方都击中，最长 2 拍，累计合法过网 78 次。在其中一组 160 分上关闭动作残差，合法过网由 37 次增加到 45 次 |
| 全身 PPO，校准动作残差 | 在另外的 256 分上从四种幅度中选中 0.25，再固定参数独立比较 512 分 | 双方各接到一拍的分数由默认幅度的 10/512 提高到 22/512，累计过网从 131 增至 141；同组完全关闭残差得到 12/512。0.25 幅度这组最长 2 拍。校准与独立检验（本地文件 `power_final_holdout/residual_gain_calibration.json`） |
| 全身 PPO 加逐拍物理前瞻 | 第 600 轮，合作落点，两个固定开球，128 个物理分支 | 2 拍、2 次过网和 5 拍、5 次过网。较长的一分为 5.60 秒，每次重规划在共享 GPU 上耗时 12–38 秒 |
| 全身 PPO 随机跑位 | 64 个场地，同时控制双方 | 达到 137 个位置目标。林丹侧、李宗伟侧平均移动 4.90 米、4.92 米，保持直立时各自峰速的中位数为 1.86 米/秒、1.95 米/秒 |
| 全身 PPO 接空中专项策略 | 128 个独立高球 | 98 次腾空击中、72 次合法过网、9 次向下扣过网，其中 2 次达到强扣阈值。另有 2 分满足下压过网、界内落球和稳定落地的完整条件 |
| 前场跳杀专长策略，推理直接出动作参数 | 双方各 12 个独立高球 | 7/24 完成腾空下压、球落对方界内和稳定着地。其中 1/24 同时达到离拍速度至少 15 米/秒、垂直速度至多 −1.5 米/秒 |
| 同一个球的跳杀、接杀和后续回球 | 使用已知可扣的高球 78856，三个预设前场防守站位 | 三次都完成强扣、对手真实接触并合法回网。总拍数均为 5，过网数分别为 5、4、5。第一种站位的强扣发生在 0.663 秒，防守者 0.928 秒击中，整分 3.0035 秒。此项指定起手高球专项，接球用共享的地面挥拍模型与接触规划。专项录像（本地文件 `front_defense_78856/best_continuous.mp4`）　全部三个站位（本地文件 `front_defense_78856/summary.json`） |
| 指定跳杀后，两个角色网络逐拍决定 | 固定前场站位，起手喂球 78856 的 3 个策略种子，另测 78857。两侧网络观测双方位置、来球、上一拍，改变目标、速度、高度和准备姿态；接球区域限制在可达点的纵向 0.14 米和横向 0.13 米以内 | 5 秒测试分别为 9/8、8/8、3/3、0/0 次触拍/过网。将第一分运行至真正失分，在 5.941 秒触网，共 11 拍、10 次合法过网。林丹侧接杀选择直线挑球，李宗伟侧随后选择中路平抽。起手强扣下压角约 7.5°。完整到失分录像（本地文件 `role_front_defense_extended/role_continuous.mp4`）　四场逐拍决策与失败案例（本地文件 `role_front_defense/summary.json`） |
| 同一前场高球允许角色自主选首拍 | 对李宗伟侧开放全部七种选择，记录连续 16 个策略种子。两侧距网约 1.6、1.7 米 | 选了 10 次网前、3 次平抽、2 次挑球和 1 次高远球，0 次杀球。在这一局面，意图头的杀球概率约为 0.0014%。16 分的首拍都实际击中并合法过网，全组共 72 拍、61 次球托底部高过网带且在单打宽度内，单分最多 6 次符合这一条件。更深的三组可扣来球中，李宗伟原始意图头给出的杀球概率约为 0.0037%。16 分逐拍物理数据（本地文件 `natural_role_front_defense/summary.json`）　首拍完整概率与选取记录（本地文件 `natural_role_front_defense/opening_choices.json`） |

30 秒的这一分里，林丹侧和李宗伟侧各打 16 拍，累计移动 10.11 米和 13.90 米，骨盆在纵向和横向的最大活动跨度分别为 0.89 × 1.11 米和 1.27 × 1.11 米。运动集中在双方接球区域。林丹侧曾在来球时选杀，前瞻预测出球会撞网，执行器改为地面回球。高球专项录像来自另一分，触拍时左右脚底分别高出地面 12.67 厘米和 11.47 厘米，离拍速度 15.40 米/秒，垂直速度 −2.01 米/秒，球托底部高出网带 11.33 厘米，落在对方单打边界内。双方在全场长回合中快移、扣杀后接续的整体成功率仍需提高。

观看 30 秒连续对拉（本地文件 `native_continuation_r1/98432.mp4`）　观看双足跳杀的实速与近景（本地文件 `../G1强化学习跳杀_实速与近景.mp4`）　观看随机步伐专项（本地文件 `power_final_holdout/footwork_794751.mp4`）　观看全身 PPO 加前瞻的五拍（本地文件 `power_lookahead_600_pair/best_continuous.mp4`）

动作时序训练为每人各 4 场比赛，双方重合 3 场，共 5 场。林丹的动作窗口来自 2012 伦敦决赛、2015 中国公开赛半决赛、2016 里约半决赛和 2017 世锦赛决赛。李宗伟的对应来源为前三场及 2016 里约决赛。战术层另外使用逐拍球型标注。整场留出的 2018 全英赛四分之一决赛中，两人各有 81 拍，预测实际选用球型的命中率为 65.4% 和 53.1%。下一拍接球九区各有 54 个有效标签，端到端命中率分别为 48.1% 和 18.5%。这些指标只衡量所标注的比赛决策。球飞行和碰撞参数尚缺与标定后的实测球速、轨迹和拍面冲量的系统校验。样本与分场评测（本地文件 `athletes_intent_expanded/evaluation.json`）　骨架观测与留场误差（本地文件 `athletes_motion/evaluation.json`）

## 三轴手腕控制、选手引拍与实际落点

新入口使用两台自由基座 G1。角色意图选择球种、线路与接球区域，控制器根据当前来球、触球时机和对手位置选挥拍。拍面接触后，MuJoCo 从球当时的位置、姿态及速度积分至下一次碰撞。完整回合中，逐拍 JSON 的 `unintercepted` 是保留球网、移去接球者后从离拍状态独立模拟的首落点；下一次真实触拍位置由另一条 `strokes` 记录。单球腕部实验则让对手站到边线外，直接测量球第一次触地。

在仓库目录运行以下命令，录像与逐拍 JSON 会写到指定输出目录。

```bash
env -u PYTHONPATH MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m supermimic.scripts.play SuperMimic-Badminton-Placement-G1 \
  --mode verified --seed 98432 --seconds 30 --workers 3 \
  --expressive-swing 0.65 --swing-guard 0.22 --swing-metered \
  --swing-prior ../checkpoints/athletes_swing_shape_extended/prior.json \
  --wrist-policy ../checkpoints/wrist_placement/landing_320.pt \
  --wrist-actor ../checkpoints/wrist_placement/bandit.pt \
  --out ../rally_results/wrist_reproduction
```

默认全场选点。加 `--reach 0.14` 将名义接球目标收至预计可接位置附近，可用于比较动作和合作对拉。姿态层根据角色、拍型、来球时间和脚步余量调节引拍幅度，挥拍前半段也能带动腰与非持拍臂。手腕层分别控制三轴角度和角速度。手腕落点预测器最初用 128 组来球训练，后续离线单拍策略用了 320 组来球、41,280 个有物理结果的动作。实场规划同时尝试预测器与策略给出的腕指令，逐个预演，并保留可以回退的原挥拍。球型对应的目标纵深和边距仍是手工标定。当前腕层的回报衡量一拍的实际结果，更长回合由双方运动控制及回球前瞻共同产生。

**同来球、同肩肘腿指令的腕部对照。** 24 个未用于训练的来球，各要求打向 6 处。触地距目标 0.75 米内算命中，未过网和出界都计失败。原腕指令 3/144，落点预测网络单独选动作 8/144，网络加逐拍物理筛选与局部优化 64/144。原腕与网络加前瞻各有 138/144 合法落地，合法球的落点误差中位数由 2.30 米降至 0.83 米。近场三个目标合计 50/72，深场为 14/72。另一组 24 个未见来球上，离线单拍网络直接选腕指令命中 11/144，原腕为 2/144。实际首次落点对照图（本地文件 `wrist_placement/实际首次落点对照.png`） · 分组统计（本地文件 `wrist_placement/summary.json`） · 三种拍面近景（本地文件 `wrist_placement/同球三种拍面与实际落点.mp4`）

**固定目标，改变弧线。** 在 10 个额外未见来球上，低弧线与上挑都瞄准距网 3.35 米的中路。20 次均合法落地，9 对实测拍面仰角和飞行最高点同时增加。低弧线和上挑的最高点中位数分别为 1.99 米和 2.65 米，离拍竖直速度分别为 5.16 和 7.44 米/秒，实际落点误差分别为 0.19 和 0.64 米。逐组触拍与落地记录（本地文件 `wrist_placement/arcs.json`）

这一版挥拍先验使用 3 场比赛的 264 个连续具名挥拍窗口，其中林丹 134 个、李宗伟 130 个；另一整场的 60 个窗口用于验证。留场的腕部最大跨度误差从 0.399 降至 0.295 个躯干长度，肘屈伸幅度误差从 32.1° 降至 28.9°。腕部总路径误差从 0.528 升至 0.544。测量来自单目转播的二维人体关键点。腕三轴、拍面法向与真实职业拍面之间的对应关系尚缺三维标定。训练与留场清单（本地文件 `athletes_swing_shape_extended/reproduce.json`） · 选手动作验证（本地文件 `athletes_swing_shape_extended/evaluation.json`） · [视频数据来源](https://zenodo.org/records/20292976)

将落点预测器也扩大至 320 组来球后，单独由网络选腕动作的命中数从 8/144 增至 16/144。加入物理筛选后为 **62/144**，原腕对照同为 3/144；合法球的落点误差中位数为 0.85 米。近场 50/72，深场 12/72，六处目标的难度差异明显。同一批 10 组固定中路目标的高低弧线对照中，扩大训练集的权重在全部 10 组都通过抬高拍面打出更高的球。最高点中位数从 2.04 米升至 2.78 米，落点误差从 0.18 米增至 0.53 米。中线目标专项与六目标专项使用不同的未见来球。扩大训练集后的实际落点（本地文件 `expanded/实际首次落点对照.png`） · 两种弧线同目标录像（本地文件 `expanded/同一落点平推与上挑.mp4`） · 逐项统计（本地文件 `expanded/summary.json`）

合作对拉动作对照的种子为 98433。按球型和角色调节引拍后，触拍前 0.38 秒的逐拍前臂滚转中位数由 11.95° 增至 21.07°，腰转由 1.77° 增至 9.72°，拍头相对骨盆的路径由 0.542 米增至 0.739 米。原控制打满 30 秒共 32 拍，新版 28.82 秒共 29 拍，均登记过网。用每侧后场各自的固定相机投影，13 个双方都通过质量筛选、同序号同角色同球种的动作中，肘部幅度与对应真人训练分布的平均误差从 25.56° 降至 21.12°。全场自由选点的另一分仅有 2 个可配对的投影动作，这两拍肘幅误差变大。该挥拍对照未启用独立腕部落点模型。双机新旧动作同屏（本地文件 `expressive_swing_264/98433_comparison.mp4`） · 逐拍运动量与匹配条件（本地文件 `expressive_swing_264/comparison.json`）

如需重训两个腕部模型，可复用上述实验生成的 8 个动作结果分片。每片由 `wrist_placement collect --power 7` 对不同开球采样，保存可核验的来球种子、观测、129 个腕动作及每个动作造成的物理结果。

```bash
env -u PYTHONPATH .venv/bin/python -m supermimic.badminton.wrist_placement train \
  --samples ../checkpoints/wrist_placement/samples_372*.npz --epochs 80 \
  --out ../checkpoints/wrist_placement/retrained_landing.pt
env -u PYTHONPATH .venv/bin/python -m supermimic.badminton.wrist_bandit train \
  --samples ../checkpoints/wrist_placement/samples_372*.npz \
  --out ../checkpoints/wrist_placement/retrained_actor.pt
```

**全场组合实跑。** 上述命令使用调整后触球时刻的来球状态和 320 组训练来球的落点预测器。98432 全场自由选点打到 12.535 秒，12 次实际触拍和 12 次过网。合作接球半径 0.14 米的 98433 打到 18.105 秒，19 次实际触拍、18 次过网。全新开球 98783 在 0.669 秒首拍触网。单拍控球精度的提高尚未普遍转化为更长的全场回合。全场逐拍（本地文件 `final/98432.json`） · 合作录像（本地文件 `final/98433.mp4`）

另一套经过同场验证的配置用标称接球平面上的来球观测和初版落点预测器。复现时将上面命令的落点权重替换为 `../checkpoints/wrist_placement/landing.pt`，再加 `--wrist-reference plane`。两个配置都保留 41,280 次动作训练的单拍策略与真实运动员引拍先验。98432 的标称平面配置打到 19.8495 秒，双方 21 次实际触拍、21 次过网，10 拍使用非零腕部修正，其中 3 拍选中单拍策略提出的腕动作或其缩放版本。两台 G1 的骨盆累计移动 7.22、8.26 米。另一开球 98571 只打出 5 拍、4 次过网。98433 的合作条件下有 26 次触拍、26 次裁判登记过网，其中 25 次过网点在单打宽度内且球托底缘高于网带。录像左右方向以图示坐标为准。全场 21 拍（本地文件 `guarded/98432.mp4`） · 独立开球（本地文件 `guarded/98571.mp4`） · 合作 26 拍（本地文件 `guarded/98433.mp4`）

21 拍一分已从保存的权重重新完整运行。两次运行的 21 次触球时刻、位置、离拍速度和各拍腕指令逐项一致。按球心穿过网面时插值，全部 21 次都是在单打宽度内过网，球托底缘最小净空 5.87 厘米。完整复跑录像（本地文件 `reproduction/98432.mp4`） · 复跑核验（本地文件 `reproduction/check.json`）

## 实尺球场与大步对拉

单打裁判边界按底线和单打边线外沿量得 13.40 × 5.18 米。两条双打边线的外沿相距 6.10 米，所有场线宽 0.04 米。新版补了中线、双打边线及双打后发球线，也修正了旧白线中心与裁判边界重合造成的 0.02 米偏差。相同模型中两侧 G1 在 0.5 秒站立预热后头顶离地约 1.28 米。启用 `--net-profile bwf` 后，八块连续刚性碰撞面与裁判共用一条网带曲线，网中央高 1.524 米、双打边线处高 1.550 米；中间按抛物线分段近似。未显式选择网型时仍可复现旧平网结果。场地尺寸、原生俯视和过网碰撞验证（本地文件 `court_scale/report.md`）

大步控制沿用 G1 的站立/走路网络，通过原生 MuJoCo 试跑拟合额外的步态参数。腿部策略在 50 Hz 读取移动指令与真实关节角、角速度，改变髋、膝、踝目标以及步态网络的速度和高度指令。启用 `--protect-support` 时，贴地腿保留原步态网络的关节目标。离地腿在足底净空 0.003 至 0.038 米之间逐渐获得额外屈伸幅度。`--leg-phase reactive` 根据本拍预计剩余飞行时间决定能否完成重心转移，并在触拍前收回额外动作。腿部增量通过原有电机和接触解算执行。

在仓库目录运行以下命令，可生成双机原速 MP4、逐拍 JSON 和足步 NPZ。输出包含 200 Hz 的实际支撑力、足底高度、髋膝角、骨盆位置，以及 50 Hz 的全身状态。每一步只取同一只脚由离地到再次着地之间的位移，另外记录支撑脚切向滑动。两版录像以同一开球和共同存活时段配对。

```bash
env -u PYTHONPATH MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m supermimic.scripts.play SuperMimic-Badminton-Placement-G1 \
  --net-profile bwf --mode verified --seed 662782 --seconds 14 --workers 3 \
  --expressive-swing 0.65 --swing-guard 0.22 --swing-metered \
  --swing-prior ../checkpoints/athletes_swing_shape_extended/prior.json \
  --wrist-policy ../checkpoints/wrist_placement/landing.pt --wrist-reference plane \
  --wrist-actor ../checkpoints/wrist_placement/bandit.pt \
  --leg-weights ../checkpoints/g1_leg_stride_flex/policy.json --leg-strength 1 \
  --leg-phase reactive --protect-support --record-legs --out ../rally_results/leg_reproduction
```

用相同配置移除 `--leg-weights`、`--leg-strength`、`--leg-phase` 及 `--protect-support` 即可生成原步法对照。额外的 `--feed front-right --start-at-base` 可从中央准备位接前场边路来球。`--feed rear-left --start-at-base --feed-time 2.30` 可比较相同后场高球。开球只初始化一次，后续各拍由真实碰撞决定轨迹。步法专项与双机得分分开统计。随机方向实速比较（本地文件 `leg_stride_flex/paired_flex_steps.mp4`） · 承重保护的独立测试（本地文件 `leg_stride_flex_support/gait_evaluation.json`）

在弧网同一开球 662782 上，用 `../checkpoints/g1_leg_stride_v2/policy.json`、`--leg-phase travel`，关闭 `--protect-support`，测试按距接球点或回位点的剩余距离放大步幅。原步法和大步版均跑满 14 秒，分别 15 和 14 次触拍，且所有球托均在单打宽度内高过当地网带。两侧实际单步水平距离中位数分别由 0.190 米增至 0.300 米、0.203 米增至 0.249 米。林丹侧骨盆的横向活动跨度由 0.41 米增至 1.24 米，李宗伟侧由 0.69 米变为 0.68 米。两侧在这段录像都没有覆盖完整半场。弧网 14 秒对拉与脚部慢镜（本地文件 `leg_stride/实尺弧网14秒大步对拉.mp4`）

同样的三种原生开球（98433、662781、662782）使用 BWF 弧网，各自最多运行 14 秒。原步法登记 37 次过网。用大屈膝权重保护承重脚，并根据来球时间决定能否完成额外重心转移的版本登记 22 次；其中 98433 由 5 次增至 12 次，其他两场均缩短。三场都没有摔倒。按各自共同时段合并真实足步，林丹侧单步距离中位数 0.200→0.270 米，李宗伟侧 0.229→0.275 米；摆动时膝关节屈伸幅度中位数分别 23.3°→27.0°、24.8°→27.7°。触拍时两踝间距在近侧从 0.259 增至 0.295 米，在远侧从 0.260 变为 0.239 米。两侧的支撑脚滑动均增加。扩大摆动步幅与打出稳定的双侧弓步属于不同的能力。弧网来球调幅录像（本地文件 `leg_stride/弧网同球跑位与击球站姿.mp4`） · 三场逐步核验（本地文件 `selection/bwf_reactive_paired_legs.json`）

按剩余距离放大步幅的版本在三个相同的 BWF 开球中合计 23 次过网，原步法为 37 次，各场最多 14 秒。对每场取双方均存活的时间段，汇总后的实际中位步长在林丹侧由 19.6 增至 27.3 厘米，在李宗伟侧由 24.9 增至 26.1 厘米。三场完整数据及逐步对照（本地文件 `selection/bwf_travel_paired_legs.json`）

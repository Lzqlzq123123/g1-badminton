> 历史实验记录。安装方式见 [项目首页](README.md)。命令中的本地模型、数据、视频与日志需另行准备。

# 两台宇树 G1 的移动羽毛球对练

每侧 G1 有自由浮动的骨盆和 29 个关节驱动器。林丹模型持左拍，李宗伟模型持右拍。球场单打边线为 13.40 × 5.18 米。MuJoCo 以 0.5 毫秒步长积分羽毛球的平移、转动和空气阻力。击球必须检测到拍弦与球托物理接触。控制器可以在独立的模拟副本预测后续飞行、筛选候选挥拍。主仿真继续使用碰撞求解产生的球速。

## 两个选手模型的训练材料

| 训练或验证观测 | 林丹 | 李宗伟 |
| --- | ---: | ---: |
| 含该选手的训练比赛数 | 5 | 5 |
| 训练来源的录像片段数 | 7 | 7 |
| 实际用于拟合的连续挥拍窗口 | 253 | 276 |
| 同场按时间留出的挥拍窗口 | 65 | 70 |
| 场地标定后用于拟合的步法窗口 | 678 | 717 |
| 两场 GGAB 训练标注中具备手位、拍型和线路的击球 | 946 | 1,016 |
| Ding 等人另外四场比赛中可归入七种拍型的具名击球 | 242 | 55 |
| 上述新增击球中，上一拍也有可用拍型的连续两拍 | 205 | 43 |
| 上述击球中，能匹配到有效击球帧姿态 | 173 | 48 |
| 对手下一拍的实际接球站位标签 | 155 | 43 |
| 2011 全英决赛的后场高远、杀、吊统计 | 233 | 240 |

八段训练来源片段合计约 50 分钟，来自六场不同比赛，两人共同出现的比赛只计一次。共保留 7,680 帧双人骨架。每位选手的训练来源各约 44 分钟。镜头切换、休息和身份不清楚的帧经过过滤，实际用于训练的运动量见上表。另在同一场 2018 全英四分之一决赛的整场录像中按标注时间匹配到 18 个有拍型的连续动作窗口。空间模型、静态击球姿态和转移概率可以使用同一拍的不同标注，表中各行有重叠。

原有伦敦奥运决赛、2018 全英四分之一决赛保留。新训练录像来自 2015 中国公开赛半决赛、2016 里约奥运半决赛和决赛、2017 世锦赛决赛。中国公开赛和里约半决赛各增加第二局片段，两人交换远近场，按局与衣色复核身份。整场留出 2019 马来西亚公开赛决赛林丹对谌龙、2017 全英决赛李宗伟对石宇奇，共 12 分钟。两场分别得到 86、25 个未参与训练的挥拍窗口。官方录像、时间区间和身份核对（本地文件 `athlete_data/expanded_video_sources.json`） · 逐段有效帧、校验值和划分（本地文件 `athlete_data/expanded_pose_audit.json`） · 原始两段录像及标注来源（本地文件 `athlete_data/sources.json`）

单目动作特征包括持拍腕行程与速度、非持拍臂位置、肘角随挥拍的变化及膝屈曲。双人骨架以 COCO 17 点记录。步法通过四条外场边线建立单应性，再根据内边线和发球线检查机位，以脚踝中点估计地面位置、移动速度和回中速度。电视画面中的髋膝投影、遮挡和摄像机视角会影响测量。起跳与落地在机器人仿真中另用脚底碰撞核验。步法标定与统计（本地文件 `athlete_data/footwork_priors.json`）

## 从真人观测到关节控制

- 每位选手分别蒸馏一个秩为 14 的分类器，按接球手位、击球高度、上一拍的拍型和线路输出七种拍型与三种线路的联合分布。基础权重有 4,011 个参数，用分解初始化和 120 步 Adam 拟合带平滑的选手战术分布。对仅标有拍型的数据，只监督来源提供的维度。两份选手权重（本地文件 `checkpoints/athletes_fullcourt`）
- 每位选手的空间决策还读取双方在场上的实时位置，预测下一拍类型和对手下一次击球时脚下的九区位置。该监督来自对手下一次实际击球的脚踝位置。对落地前已被接走的球，人体站位只能作为回球目标的近似。后场的高远、杀、吊条件概率另外按正手、反手和头顶位拟合。空间模型及逐场验证（本地文件 `athlete_data/spatial_evaluation.json`） · 逐拍来源（本地文件 `athlete_data/spatial_stroke_rows.jsonl`） · 四场对应的 BWF 转播（本地文件 `source/ding2022_fixture_sources.json`） · [Ding 等人的原始研究](https://github.com/Ning-D/Evaluate_Badminton_Stroke)
- 全场控制器用当前羽毛球状态预判可达击球点，用足部接触实际移动到位。NVIDIA 发布的 G1 站立及行走 ONNX 策略以 50 Hz 观测全身，输出腿和腰的 15 个位置目标。运动速度和回中目标受选手步法统计调节。挥拍侧采用逆运动学、从真实仿真触球样本拟合的逆模型和原生物理短时搜索，另一侧手臂参与准备动作。两人共享底层平衡与挥拍求解器。步法权重版本与来源（本地文件 `g1_footwork/README.md`）
- 自由落体和空气阻力积分决定每一拍。合作课程可限制目标与对方可达位置的距离。把命令中的 `--reach` 设为零即使用不裁剪的战术目标。两种模式分别统计，机器人单纯走四角和开球前移至准备位的距离也与回合中走位分开计算。

## 选手风格的独立检查

| 指标 | 林丹 | 李宗伟 |
| --- | ---: | ---: |
| 不同对手留出赛，下一拍类型和线路负对数似然，旧模型 → 扩充后 | 2.755 → 2.105 | 2.137 → 1.972 |
| 同一指标，用对方的扩充模型预测 | 1.667 | 1.793 |
| 两场全新录像上，九个动作描述量中误差下降的数量 | 2/9 | 7/9 |
| 空间模型在单独留出比赛上预测下一接球九区的准确率，隐藏位置 → 使用位置 | 42.6% → 48.1% | 25.9% → 31.5% |

前两行的真实相邻组合分别仅 28、10 对。动作比较评的是运动模板，使用腰腿与球拍的实际结果另作物理仿真评估。最后一行各有 54 个接球位置样本。该场专门从空间模型中留出，基础 GGAB 战术模型曾用过同场的其他统计。以上结果不足以给出可辨认两名选手的还原百分比。固定留出集新旧模型对照（本地文件 `rally_results/fullcourt_fixed_holdout.json`）

从两场模拟对练的实际轨迹提取到林丹风格 10 个、李宗伟风格 8 个动作窗口。对照前述整场留出的真人录像，持拍腕峰速中位数分别为机器人 3.35、2.39，对应真人 3.01、3.43，单位为躯干长度/秒。这批模拟轨迹中两位的腕速顺序与真人相反。膝屈曲中位数分别是 0.24、0.17 弧度，真人是 0.39、0.23 弧度。统计比较需要注明取景、脚步、来球分布和样本量。机器人实测关节与真人姿态对比（本地文件 `rally_results/mobile_robot_vs_human.json`） · 同一记后场来球下的两套策略（本地文件 `rally_results/全场选手模型_同球比较.png`）

## 全场实测

四段原速录像合辑（本地文件 `../G1羽毛球实测_四段独立回合.mp4`）全长约 49 秒，依次播放实际发球与接发、无限制后场回击、30 秒移动合作回合及实战腾空下压。每段都是独立物理回合，画面角标标明切换。章节与原片校验（本地文件 `rally_results/全场视频章节.json`）

在新个人模型的一个完整合作回合中，两机 30 秒共触球 35 次、合法过网 34 次，最后一拍出现在 29.969 秒，测试时限截在空中。目标相对对方可接位置的最大偏移设为 0.20 米。两侧骨盆实际前后跨度为 0.77、0.84 米，横向跨度为 0.69、0.41 米，累计移动路径为 7.42、7.59 米。完整 30 秒录像（本地文件 `development/fullcourt_latest_braking_8221.mp4`） · 原生事件及轨迹（本地文件 `development/fullcourt_latest_braking_8221.json`） 另一开发种子 8253 使用冻结版刹步与拍面修正，同样达到 30 秒，31 拍全部合法过网。两段录像共用个人风格权重和原始近身逆模型，终段都运行实际全身动态规划。第二段 30 秒原速录像（本地文件 `development/fullcourt_mobile_strokes_8253.mp4`） · 冻结控制器与权重（本地文件 `versions/mobile_contact_planner_2342.tar.gz`）

- 四个开球课程分别将球送到左右前场和左右后场。开球前接球机器人通过真实步态走到准备区，开球后每分独立继续。解除目标距离限制，四次均有真实击球过网，两次对手回击，合计六次过网。右后场样本的第一次接球距网约 4.95 米，对手在约 2.39 米处回击。四次最后均落在单打界内。四角逐次实测（本地文件 `rally_results/fullcourt_four_corners.json`） · 右后场原速视频（本地文件 `development/fullcourt_rear-right_8247.mp4`）
- 受控高球的四次新来球中，两台机器人均实现离地击球、出球向下、合法过网、对场界内落地以及自身站稳。双脚离地通过地板接触和最低足底高度双重核对。新来球跳杀验证（本地文件 `rally_results/jump_smash_heldout_4feeds.json`） · 受控跳杀录像（本地文件 `../G1空中下压与落地.mp4`）
- 在较早的合作目标设置（最大目标偏移 0.40 米）上，两侧各有一拍双足离地、向下过网并由对手接回。重建的前 8 秒逐拍一致，继续到 10.58 秒的第 13 拍触网，合计 13 击、12 次过网。两人累计走 3.43、3.20 米，净纵向跨度 0.59、0.66 米，净横向跨度 0.89、0.48 米。演示启用了允许在可达高球上尝试起跳的模式；两次成功下压都发生在各自战术选择杀球时。两个新随机种子强制由选手模型选杀才起跳，各次均有一次真实空中下压，均触网。10.58 秒完整回合（本地文件 `../自由双足跳杀回合_8201.mp4`） · 原生轨迹、冻结版本及逐拍复现（本地文件 `rally_results/fullcourt_jump_frozen_summary.json`） · 8721（本地文件 `rally_results/fullcourt_jump_policy_8721.json`） · 8722（本地文件 `rally_results/fullcourt_jump_policy_8722.json`）
- 移动击球逆模型沿用近身版本从 220 组真实触球拟合的参数，额外用 12 个移动训练种子得到的 72 个有效过网样本拟合径向基函数残差。21 维输入包含羽球速度、相对击球点、臂角、骨盆速度、高度和目标位移，输出 6 个挥拍修正量。学习到的平均改进须在同一控制器、同一组新发球上验证。训练样本（本地文件 `rally_results/mobile_stroke_training_samples.npz`） · 训练轨迹（本地文件 `rally_results/mobile_stroke_training.json`）

另一个选手策略版本加入击球节奏，只用严格相邻的真实击球时间差学习各拍型从出拍到对手接球的时长。林丹、李宗伟分别有 217、49 条训练间隔。该预测头单独留出的 70、71 条观测上，平均绝对误差分别由只用个人全局中位数的 0.285、0.206 秒降为 0.124、0.151 秒。实战得分和延长回合需另外检验。击球节奏统计（本地文件 `athlete_data/stroke_rhythm.json`） · 含节奏的选手模型（本地文件 `checkpoints/athletes_tempo`）

统一的实球发球、接发、移动及计分入口实测两分。每分开始时释放一只静止羽毛球，随后由发球队员用球拍击出。两分都合法发球并由接发方过网，含发球的真实击球数分别为 4、3，发球以后共计 5 次合法过网。这一小段比分为李宗伟风格 G1 领先 2 比 0。第一分中林丹另有一次双脚离地的跳杀尝试，没有击中下一拍。共享的发球动作尚未针对两位运动员分别学习。实球发球至回合结束的原速录像（本地文件 `rally_results/native_racket_serve_aligned.mp4`） · 两分逐拍和裁判数据（本地文件 `rally_results/native_scored_aligned_two_points.json`）

在一组预留的 6 个合作开局上，0.20 米目标限制、移动残差和自主跳杀模式的过网数为 3、4、3、7、4、14，中位数 4，6 次均未到 30 秒。其中一次摔倒。这组配置与上方 30 秒开发演示的底层击球器不同。另 4 个允许完整战术目标的固定开局上，65 例对齐之前的移动残差平均 0.75 次过网，原近身逆模型平均 1.00 次。这组数据同时用于对照，两者均低于稳定全场对打所需的表现。6 次合作测试（本地文件 `rally_results/fullcourt_mobile_holdout_cooperative.json`） · 4 次不裁剪测试（本地文件 `rally_results/fullcourt_mobile_holdout_expanded.json`） · 相同条件的原模型（本地文件 `rally_results/fullcourt_mobile_holdout_base.json`）

修正击球时刻对齐后，在三个新的随机开局 8971、8972、8973 上允许使用完整场地、运动员自行选择跳杀，并按距截击点的距离控制加速与刹车。常规个人策略的合法过网数依次为 **1、1、11**。最好的一分实打 **12.376 秒**，两机分别走了 **6.19、7.17 米**，横向净跨度 **1.22、1.77 米**，最后因球落地结束。单独加上录像拟合的击球节奏后，同三个开局为 **1、2、4** 次。保留普通版为主入口，节奏头另存。12.38 秒不限制落点的原速录像（本地文件 `../G1全场不限制落点_8973.mp4`） · 闭环全场新开局（本地文件 `rally_results/athlete_base_fresh_fullcourt.json`） · 相同开局的节奏模型（本地文件 `rally_results/athlete_tempo_fresh_fullcourt.json`）

## 重跑

在本项目目录运行。视频姿态提取使用安装了 Ultralytics、PyTorch、OpenCV 的视觉环境。训练与仿真使用本项目的 uv 环境。按下列顺序重建步法、空间模型和选手策略。

```bash
env PYTHONPATH="$PWD/src" python -m supermimic.scripts.extract_additional_badminton_pose --data ../athlete_data
env PYTHONPATH="$PWD/src" python -m supermimic.badminton.footwork_data --data ../athlete_data
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 uv run --frozen python -m supermimic.badminton.spatial_tactics --data ../athlete_data
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 uv run --frozen python -m supermimic.scripts.train_badminton_styles --extra-poses --extra-tactics --output ../checkpoints/athletes_fullcourt
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 uv run --frozen python -m supermimic.scripts.compare_badminton_styles --baseline ../checkpoints/athletes_aligned --candidate ../checkpoints/athletes_fullcourt --unseen-poses ../athlete_data/unseen_matches --report ../rally_results/fullcourt_fixed_holdout.json
```

`SuperMimic-Badminton-FullCourt-G1` 接入 SuperMimic 的训练和运行入口；原版 PPO 接球、双机 PPO 与近身合作回球仍可按[原实验说明](BADMINTON.md)独立复现。

```bash
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 uv run --frozen python src/supermimic/scripts/train.py SuperMimic-Badminton-FullCourt-G1 --profiles ../checkpoints/athletes_fullcourt --seeds 8301..8312 --reach .28 --seconds 8 --output /tmp/g1_mobile.npz --report /tmp/g1_mobile_train.json
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl uv run --frozen python src/supermimic/scripts/play.py SuperMimic-Badminton-FullCourt-G1 --profiles ../checkpoints/athletes_fullcourt --model /tmp/g1_mobile.npz --seeds 8451 --reach 0 --seconds 30 --video /tmp/g1_fullcourt.mp4 --report /tmp/g1_fullcourt.json
```

有计分的正常入口可在两个独立选手策略间进行比赛。真实发球从静止释放的羽毛球起步，发球与接发在同一个 MuJoCo 状态连续进行。`--points 2` 运行两分；设为 0 运行至三局两胜或某分因仿真终止而无法裁决。按这些历史比赛使用的 21 分赛制设置发球方、对角发球区与换边。

```bash
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl uv run --frozen python -m supermimic.badminton.game --jump policy --points 2 --seconds 25 --profiles ../checkpoints/athletes_fullcourt --stroke-model ../checkpoints/g1_moving_aligned.npz --reach 0 --output /tmp/singles_points.json --video /tmp/singles_first_point.mp4
```

逐拍标注另记录了求解器为难球改变截击时间的情况。首次移动训练中的七个样本按原定时刻保存了输入，对应的专家动作来自另一个时刻。重新拟合的 `g1_moving_aligned.npz` 使用其余 65 个确认对齐的样本。当前训练程序会为实际选中的截击时刻重算输入，并跳过无法用原拍面基底表示的修正。逐样本对齐审计（本地文件 `rally_results/mobile_stroke_alignment.json`）


另以八个前后左右的移动开局补充专家示范：28 次实际球拍接触、27 次合法过网。保留的 18 个新增样本均可追溯至对手真实接球或球在对场界内落地，实际触球深度 1.05–5.26 米。将训练矩阵由 65 扩至 83 后，预留的四角配对评估合计过网数为 6 比 6，四角均至少过网一次。按预先确定的标准保留 65 例模型用于主入口。四角扩训与配对结果（本地文件 `corner_residual_8911/comparison.json`） · 83 条对齐状态与动作（本地文件 `corner_residual_8911/aligned_samples.npz`）

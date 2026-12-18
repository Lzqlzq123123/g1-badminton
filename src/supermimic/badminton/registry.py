from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

from .shared_policy import RallyRunnerCfg, SharedRallyRunner
from .task import make_env_cfg

RECEIVE_ID = "SuperMimic-Badminton-Receive-G1"
RALLY_ID = "SuperMimic-Badminton-Rally-G1"
COOPERATIVE_ID = "SuperMimic-Badminton-Cooperative-G1"
SELFPLAY_ID = "SuperMimic-Badminton-SelfPlay-G1"
POWER_ID = "SuperMimic-Badminton-Power-G1"
FULLCOURT_ID = "SuperMimic-Badminton-FullCourt-G1"
PLACEMENT_ID = "SuperMimic-Badminton-Placement-G1"
BADMINTON_TASKS = (RECEIVE_ID, RALLY_ID)


def register_tasks():
  for players, task_id in enumerate(BADMINTON_TASKS, start=1):
    runner = unitree_g1_ppo_runner_cfg()
    if players == 2:
      runner = RallyRunnerCfg(**vars(runner))
    runner.experiment_name = (
      "g1_badminton_receive" if players == 1 else "g1_badminton_rally"
    )
    runner.obs_groups = {"actor": ("actor",), "critic": ("actor",)}
    runner.logger = "tensorboard"
    runner.upload_model = False
    runner.clip_actions = 1.0
    register_mjlab_task(
      task_id=task_id,
      env_cfg=make_env_cfg(players),
      play_env_cfg=make_env_cfg(players, play=True),
      rl_cfg=runner,
      runner_cls=SharedRallyRunner if players == 2 else None,
    )

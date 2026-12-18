"""Record consecutive points of the first singles game with the learned native actors."""

import argparse
import json
import os
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .court_turn import CourtTurnPolicy
from .game import SinglesScore
from .native_duel import episode
from .native_duel_receive import Reception
from .running_gait import RunningGait


def append_result_card(video, score):
  """Append one scoreboard second after the last physical frame without re-encoding play."""
  import imageio_ffmpeg
  from PIL import Image, ImageDraw, ImageFont

  cjk = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
  card = Image.new("RGB", (960, 540), (22, 44, 49))
  draw = ImageDraw.Draw(card)
  if cjk.exists():
    title, sides = "本局结束", "林丹侧                         李宗伟侧"
    small = ImageFont.truetype(str(cjk), 28, index=2)
  else:
    title, sides = "Final score", "Lin Dan side             Lee Chong Wei side"
    small = ImageFont.load_default(size=28)
  draw.text((480, 138), title, font=small, fill=(185, 212, 207), anchor="mm")
  draw.text((480, 201), sides, font=small, fill="white", anchor="mm")
  draw.text(
    (480, 303),
    f"{score[0]}   -   {score[1]}",
    font=ImageFont.load_default(size=80),
    fill=(255, 218, 139),
    anchor="mm",
  )
  with tempfile.TemporaryDirectory(dir=video.parent) as tmp:
    folder = Path(tmp)
    played = folder / "played.mp4"
    os.link(video, played)
    clip = folder / "score.mp4"
    stream = imageio_ffmpeg.write_frames(
      str(clip), card.size, fps=25, codec="libx264", quality=7, macro_block_size=1
    )
    try:
      stream.send(None)
      pixels = card.tobytes()
      for _ in range(25):
        stream.send(pixels)
    finally:
      stream.close()
    combined = folder / "final.mp4"
    concatenate(folder, [played.name, clip.name], combined)
    combined.replace(video)


def concatenate(folder, files, video):
  manifest = folder / "segments.txt"
  manifest.write_text("".join(f"file '{name}'\n" for name in files))
  subprocess.run(
    [
      "ffmpeg",
      "-v",
      "error",
      "-y",
      "-f",
      "concat",
      "-safe",
      "1",
      "-i",
      str(manifest),
      "-c",
      "copy",
      "-movflags",
      "+faststart",
      str(video),
    ],
    check=True,
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--state", required=True, type=Path)
  p.add_argument("--reception", type=Path, help="Optional trained reception actors")
  p.add_argument(
    "--preview-reach",
    action="store_true",
    help="Select later rally intercepts with a shadow G1 walking rollout",
  )
  p.add_argument(
    "--cover-policy",
    type=Path,
    help="Choose defensive bases from observed physical returns",
  )
  p.add_argument(
    "--turning", type=Path, help="Court-relative pursuit heading policy JSON"
  )
  p.add_argument(
    "--running-gait", type=Path, help="Learned forward running feedback JSON"
  )
  p.add_argument(
    "--keep-service-return",
    action="store_true",
    help="Use the original service return and the learned gait in the ensuing rally",
  )
  p.add_argument(
    "--air-option",
    action="store_true",
    help="Audition a reachable live high ball in a separate physical court before committing to a jump",
  )
  p.add_argument("--out", required=True, type=Path)
  p.add_argument(
    "--keep-points",
    action="store_true",
    help="Keep each point's original clip, events and 200 Hz foot measurements",
  )
  p.add_argument("--points", type=int, default=6)
  p.add_argument("--seed", type=int, default=986341)
  p.add_argument("--workers", type=int, default=2)
  p.add_argument("--seconds", type=float, default=25)
  a = p.parse_args()
  if a.points < 1 or a.seconds <= 0:
    p.error("points and seconds must be positive")
  if (a.keep_service_return or a.preview_reach or a.cover_policy) and not a.reception:
    p.error("A reception option requires --reception")
  if a.preview_reach and a.cover_policy:
    p.error("Choose one experimental reception option")
  reception_type = Reception
  reception_args = {}
  if a.preview_reach:
    from .native_reach import ReachPreviewReception

    reception_type = ReachPreviewReception
  if a.cover_policy:
    from .native_cover import CoverageReception

    reception_type = CoverageReception
    reception_args["cover"] = json.loads(a.cover_policy.read_text())
  with np.load(a.state) as state:
    actors = state["actors"]
    generation = int(state["generation"])
  receive_actors = None
  if a.reception:
    with np.load(a.reception) as reception:
      receive_actors = reception["actors"]
  turning = CourtTurnPolicy.load(a.turning) if a.turning else None
  gait = RunningGait.load(a.running_gait) if a.running_gait else None
  a.out.mkdir(parents=True, exist_ok=True)
  score = SinglesScore()
  log = []
  if a.keep_points:
    (a.out / "points").mkdir(exist_ok=False)
  source = (
    nullcontext(a.out / "points")
    if a.keep_points
    else tempfile.TemporaryDirectory(dir=a.out)
  )
  with source as tmp:
    folder = Path(tmp)
    files = []
    for n in range(a.points):
      clip = folder / f"point_{n:03}.mp4"
      before = score.points.copy()
      server = score.server
      task = (a.seed + n, "trained", actors, a.seconds, a.workers, clip)
      policy = (
        reception_type(
          receive_actors,
          a.seed + n,
          keep_service_return=a.keep_service_return,
          **reception_args,
        )
        if receive_actors is not None
        else None
      )
      point = episode(
        task,
        server_and_score=(server, before),
        reception=policy,
        turning=turning,
        running_gait=gait,
        air_option=a.air_option,
        leg_trace_path=clip.with_suffix(".legs.npz") if a.keep_points else None,
      )
      winner = point["winner"]
      if winner is not None:
        score.point(winner)
      after = score.game_scores[-1] if score.game_scores else score.points.copy()
      point.update(
        point_index=n + 1, score_before=before, score_after=after, server=server
      )
      log.append(point)
      if a.keep_points:
        clip.with_suffix(".json").write_text(json.dumps(point, allow_nan=False))
      files.append(clip.name)
      print(
        f"Point {n + 1}, {before} -> {after}; {point['outcome']['reason']}", flush=True
      )
      if score.game_scores or winner is None:
        break
    video = a.out / "consecutive_points.mp4"
    concatenate(folder, files, video)
  if score.game_scores:
    append_result_card(video, after)
  report = dict(
    seed=a.seed,
    generation=generation,
    reception_checkpoint=str(a.reception) if a.reception else None,
    turning_checkpoint=str(a.turning) if a.turning else None,
    running_gait_checkpoint=str(a.running_gait) if a.running_gait else None,
    preview_reach=a.preview_reach,
    air_option=a.air_option,
    cover_policy=str(a.cover_policy) if a.cover_policy else None,
    keep_service_return=a.keep_service_return,
    server_opening=0,
    real_time_speed=1,
    final_score=after,
    points=log,
    completed_game=bool(score.game_scores),
    result_card_seconds=int(bool(score.game_scores)),
  )
  (a.out / "consecutive_points.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
  main()

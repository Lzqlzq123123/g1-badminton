"""Fetch an exact, reproducible prefix from the authors' Fine-Badminton video ZIP."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://zenodo.org/api/records/20292976/files/Fine-Badminton.zip/content"
# Byte locations are the local-file offsets in the authors' 6,455,837,331-byte
# ZIP central directory. Each range checks its absolute offset and member name.
START = {
  1: 76029,
  2: 502101433,
  3: 1159431608,
  4: 1897871052,
  6: 2677849189,
  7: 3625521178,
}
EXPECTED = {
  1: "Peter Hoeg Gade",
  2: "Kenichi Tago",
  3: "Lin Dan (CHN) VS Simon Santoso",
  4: "Lee Chong Wei vs Kento Momota",
  6: "2010 Asian Games MS Final",
  7: "2014 Asian Games",
}
MIB = 1024**2


def fetch(i, out, total_mib, workers):
  out.mkdir(parents=True, exist_ok=True)
  begin = START[i]

  def read(pair):
    a, b = pair
    params = {"swing_prefix": f"{i}-{a}-{b}"}
    header = {"Range": f"bytes={a}-{b}"}
    for attempt in range(5):
      try:
        response = requests.get(URL, params=params, headers=header, timeout=(15, 65))
        response.raise_for_status()
        if (
          response.headers.get("Content-Range") != f"bytes {a}-{b}/6455837331"
          or len(response.content) != b - a + 1
        ):
          raise ValueError("Invalid content range")
        return response.content
      except (requests.RequestException, ValueError):
        if attempt == 4:
          raise
        time.sleep(2**attempt)

  end = begin + total_mib * MIB
  ranges = [(a, min(a + 4 * MIB, end) - 1) for a in range(begin, end, 4 * MIB)]
  pack = zlib.decompressobj(-15)
  digest = hashlib.sha256()
  mp_hash = hashlib.sha256()
  with tempfile.TemporaryDirectory(dir=out) as tmp:
    prefix = Path(tmp) / "prefix.mp4"
    with ThreadPoolExecutor(workers) as pool, prefix.open("wb") as sink:
      for k, block in enumerate(pool.map(read, ranges)):
        digest.update(block)
        if k == 0:
          if block[:4] != b"PK\x03\x04" or struct.unpack_from("<H", block, 8)[0] != 8:
            raise ValueError("Unexpected ZIP header or compression")
          n, e = struct.unpack_from("<HH", block, 26)
          filename = block[30 : 30 + n].decode("utf-8")
          if EXPECTED[i] not in filename:
            raise ValueError(filename)
          block = block[30 + n + e :]
        decoded = pack.decompress(block)
        sink.write(decoded)
        mp_hash.update(decoded)
    result = Path(tmp) / "clip.mp4"
    remux = subprocess.run(
      [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(prefix),
        "-an",
        "-map",
        "0:v:0",
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        str(result),
      ],
      capture_output=True,
      check=True,
    )
    metadata = json.loads(
      subprocess.check_output(
        [
          "ffprobe",
          "-v",
          "error",
          "-select_streams",
          "v:0",
          "-show_entries",
          "stream=width,height,r_frame_rate,nb_frames,duration",
          "-of",
          "json",
          str(result),
        ]
      )
    )["streams"][0]
    path = out / f"match{i:02}_prefix.mp4"
    os.replace(result, path)
    record = dict(
      source=URL,
      member=filename,
      compressed_range=[begin, end - 1],
      compressed_range_sha256=digest.hexdigest(),
      uncompressed_prefix_sha256=mp_hash.hexdigest(),
      frames=metadata,
      remux_note="Only initial bytes downloaded. The last GOP may be incomplete; downstream extraction discards the final two seconds.",
      remux_log=remux.stderr.decode()[-300:],
    )
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(i, metadata, flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--match", type=int, choices=START, required=True)
  ap.add_argument("--mib", type=int, default=160)
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument(
    "--out", type=Path, default=Path("../athlete_data/source/fine_badminton/pose_media")
  )
  args = ap.parse_args()
  fetch(args.match, args.out, args.mib, args.workers)

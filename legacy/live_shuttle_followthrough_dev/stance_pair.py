"""Pair native points with distinct, preregistered pre-service robot stances."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json

import mujoco
import numpy as np
from supermimic.badminton import game, native_duel

from evaluate import OUT, run

# Server depth, server signed court-width delta, receiver depth, receiver
# signed court-width delta, all relative to the native formation, in metres.
STANCES = {
    929420: (-.15, -.10, +.10, +.09),
    929421: (+.14, +.09, -.15, -.10),
    929422: (-.12, +.15, +.18, -.13),
    929423: (+.17, -.14, -.12, +.12),
    929424: (+.11, +.13, -.10, -.17),
    929425: (-.16, -.16, +.13, +.15),
    929426: (+.19, -.09, -.16, +.08),
    929427: (-.10, +.14, +.16, -.09),
}


def fingerprint(*arrays):
    return sha256(b"".join(np.ascontiguousarray(a, dtype="<f8").tobytes()
                           for a in arrays)).hexdigest()


class ServicePhysics:
    """Scope the stance change to the first forward in native service setup."""

    def __init__(self, side, score, offsets):
        self.side, self.score, self.offsets = side, score, offsets
        self.forwards = 0
        self.data = None
        self.record = {}

    def __getattr__(self, key):
        return getattr(mujoco, key)

    def mj_forward(self, model, data):
        self.forwards += 1
        roots = [model.joint(name + "/floating_base_joint").qposadr[0] for name in game.SIDES]
        if self.forwards == 1:
            self.data = data
            lateral = .70 if self.score % 2 == 0 else -.70
            for i, root in enumerate(roots):
                sign = 2 * i - 1
                original = sign * np.array([2.8, lateral])
                assert np.array_equal(data.qpos[root:root+2], original)
                depth, width = self.offsets[:2] if i == self.side else self.offsets[2:]
                data.qpos[root:root+2] += sign * np.array([depth, width])
            self.record["prepared_root_qpos"] = [data.qpos[q:q+7].tolist() for q in roots]
            self.record["prepared_sha256"] = fingerprint(data.qpos, data.qvel, data.ctrl)
        mujoco.mj_forward(model, data)
        if self.forwards == 2:
            assert data is self.data
            foot_ids = [[model.body(f"{name}/{leg}_ankle_roll_link").id
                         for leg in ("left", "right")] for name in game.SIDES]
            self.record["settled_feet_xy"] = data.xpos[foot_ids, :2].tolist()
            self.record["settled_sha256"] = fingerprint(data.qpos, data.qvel, data.ctrl)
            self.record["settled_service_release_qpos"] = data.qpos.tolist()
            self.record["settled_service_release_qvel"] = data.qvel.tolist()
            self.record["settled_service_release_ctrl"] = data.ctrl.tolist()


@contextmanager
def initial_stance(seed):
    original = native_duel.launch_racket_serve

    def serve(court, server, score, workers=1):
        physics = ServicePhysics(server, score, STANCES[seed])
        assert game.mujoco is mujoco
        game.mujoco = physics
        try:
            delivery = original(court, server, score, workers=workers)
        finally:
            game.mujoco = mujoco
        assert physics.forwards == 2
        delivery.event["paired_stance"] = physics.record
        delivery.event["paired_stance"]["offsets_m"] = STANCES[seed]
        delivery.event["paired_stance"]["native_service_fault"] = delivery.fault
        return delivery

    native_duel.launch_racket_serve = serve
    try:
        yield
    finally:
        native_duel.launch_racket_serve = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=range(4), required=True)
    args = p.parse_args()
    for seed in sorted(STANCES)[args.shard::4]:
        modes = ("control", "follow") if seed % 2 == 0 else ("follow", "control")
        for mode in modes:
            out = OUT / f"{mode}_stance"
            out.mkdir(exist_ok=True)
            with initial_stance(seed):
                run(seed, out, mode, False)
            result = json.loads((out / f"{seed}.json").read_text())
            opening = result["initial_serve"]
            hit = next((shot for shot in result["strokes"] if shot.get("kind") == "service"), {})
            print(seed, mode, opening["paired_stance"]["settled_sha256"],
                  hit.get("outgoing_velocity"), flush=True)


if __name__ == "__main__":
    main()

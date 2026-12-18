"""Process-local air/ground ownership for a continuous native rally."""
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

from supermimic.badminton import native_air_option, native_duel
from supermimic.badminton.match import Match
from supermimic.badminton.scene import PHYSICS_DT, SIDES

BASE=Path(__file__).resolve().parent.parent
for name in ("live_shuttle_air_contact_dev", "live_shuttle_air_generalization_dev",
             "live_shuttle_air_continuation_dev"):
    sys.path.insert(0,str(BASE/name))
import adapter
import continuation
import generalize


class LandingGate:
    """Motor release and current measured bilateral support are both required."""
    def __init__(self, side, origin, start):
        self.side, self.origin = side, origin
        self.events = {"side":SIDES[side],"engaged_s":start-origin}
        self.open=False
        self.bilateral=0.
        self.last_t=None
        self.blocked=dict(follow=0,early_handoff=0,ground_stance=0,receiver_wait=0,
                          nested_air_audition=0)

    def track(self, data, court):
        if self.open or self.last_t==data.time:
            return
        dt=PHYSICS_DT if self.last_t is None else data.time-self.last_t
        self.last_t=data.time
        r=court.recovery
        if r is None:
            return
        r.observe(court,data)
        t=data.time-self.origin
        for key, event in (("airborne",r.first_air), ("hit",r.hit), ("racket_release",r.release),
                           ("touchdown",r.touchdown), ("native_first_stable",r.first_stable)):
            if event is not None:
                self.events.setdefault(key+"_s",(event["time"] if isinstance(event,dict) else event)-self.origin)
        rot=data.xmat[r.walk.pelvis,8]
        vz=data.qvel[r.walk.angular-1]
        let_stand=(r.loaded>=1.).all() and data.xpos[r.walk.pelvis,2]>.55 and rot>.90 and abs(vz)<.45
        self.bilateral=self.bilateral+dt if let_stand else 0.
        if court.jump_side is None and (r.release is not None or not r.saw_hit):
            stable=r.stable_s if r.first_air is not None else self.bilateral
            if stable>=.12 and let_stand:
                self.open=True
                self.events.update(ground_ready_s=t,ground_ready_load_n=r.loaded.tolist(),
                                   stable_support_s=stable)

    def summary(self):
        return dict(**self.events,blocked=self.blocked,ground_ready=self.open)


def measured_finish(match,recovery):
    """Do not advance any live or scored physics during logging."""
    recovery.observe(match.court,match.data)
    t=match.data.time-match.start
    evidence=recovery.evidence(match.start)
    evidence.update(point_end_s=t,physics_end_s=t,return_to_base=None)
    np.savez_compressed(match.court.duel_leg_trace_path.with_suffix(".recovery.npz"),
                        samples=np.asarray(recovery.rows),columns=adapter.COLUMNS,
                        point_start=match.start,point_end=match.data.time)
    return evidence


def gate_for(court):
    gate=getattr(court,"landing_gate",None)
    return gate if gate is not None and not gate.open else None


@contextmanager
def controls(ground_stack):
    """Install existing air audition and ground candidates once for this process."""
    native_court=native_duel.DuelCourt
    saved=(native_air_option.AirOption,native_air_option._shadow_result,native_air_option.plan_mobile_fast,
           adapter.TrialCourt.drive,adapter.TrialCourt.match_class,adapter.Recovery,adapter.finish_recovery,
           adapter.plan_mobile_fast)
    try:
        with ground_stack("lane_follow",replay=True):
            adapter.install(native_court.match_class,"wrist")
            generalize.install(adapter,"transfer",False,None,False)
            continuation.install_replant(adapter,True,True,False)
            adapter.finish_recovery=measured_finish
            inherited=adapter.TrialCourt
            observer=inherited.match_class
            planner=native_duel.DuelPlanner

            class CombinedPlanner(planner):
                def __init__(self,*args,**kwargs):
                    super().__init__(*args,**kwargs)
                    self.reach_events=[]

                def update_cue(self,data,striker):
                    if gate_for(self.court) is None:
                        super().update_cue(data,striker)

                def play_jump_turn(self,env,side,previous,rng):
                    court=self.court
                    gate=gate_for(court)
                    if gate is None:
                        return super().play_jump_turn(env,side,previous,rng)
                    if gate.side!=side:
                        gate.blocked["nested_air_audition"]+=1
                        return False
                    gate.blocked["receiver_wait"]+=1
                    # Carry on the same free ball and native recovery. If the
                    # ball lands first, normal scoring ends this attempt.
                    while not env.reason and env.judge.receiver.item()==side and gate_for(court):
                        cmd=court.ready.copy()
                        court.drive(env.data,cmd)
                        env.step(cmd)
                    return True

            class CombinedMatch(observer):
                def __init__(self,court,*args,**kwargs):
                    super().__init__(court,*args,**kwargs)
                    court.live_data=self.data
                    court.live_origin=self.start
                    self.landing_handoffs=[]

                def guard(self,ctrl):
                    gate=gate_for(self.court)
                    if gate is not None:
                        if self.current_release is not None and self.data.time-self.current_release[1]<=.095:
                            gate.blocked["follow"]+=1
                        return ctrl
                    return super().guard(ctrl)

                def run(self,commands):
                    gate=gate_for(self.court)
                    if gate is not None:
                        gate.blocked["early_handoff"]+=1
                        return Match.run(self,commands)
                    return super().run(commands)

                def step(self,ctrl):
                    before=self.court.landing_gate
                    super().step(ctrl)
                    gate=self.court.landing_gate
                    if gate is not None:
                        if gate is not before or not any(g is gate for g in self.landing_handoffs):
                            self.landing_handoffs.append(gate)
                        gate.track(self.data,self.court)

                def motion_report(self):
                    t=self.data.time
                    out=super().motion_report()
                    assert self.data.time==t
                    out["air_ground_handoffs"]=[g.summary() for g in self.landing_handoffs]
                    return out

            class CombinedCourt(inherited):
                match_class=CombinedMatch
                landing_gate=None
                live_data=None

                def engage(self,data,side):
                    super().engage(data,side)
                    if data is self.live_data:
                        self.landing_gate=LandingGate(side,self.live_origin,data.time)

                def release(self):
                    gate=gate_for(self)
                    if gate is not None and self.jump_side is not None:
                        t=self.recovery_data.time-gate.origin
                        gate.events["motor_released_s"]=t
                        if self.jump_strike is None:
                            gate.events["approach_aborted_s"]=t
                            gate.open=True
                    super().release()

                def drive(self,data,ctrl):
                    gate=gate_for(self)
                    if data is not self.live_data or gate is None or self.jump_side is not None:
                        return super().drive(data,ctrl)
                    gate.track(data,self)
                    if gate.open:
                        return super().drive(data,ctrl)
                    walker=self.walkers[gate.side]
                    apply=walker.apply

                    def stand(sample,command,drive,**kwargs):
                        return apply(sample,np.zeros_like(command),drive,**kwargs)

                    walker.apply=stand
                    gate.blocked["ground_stance"]+=1
                    try:
                        return super().drive(data,ctrl)
                    finally:
                        del walker.apply

            native_duel.DuelCourt,native_duel.DuelPlanner=CombinedCourt,CombinedPlanner
            try:
                yield
            finally:
                native_duel.DuelCourt=native_court
    finally:
        (native_air_option.AirOption,native_air_option._shadow_result,native_air_option.plan_mobile_fast,
         adapter.TrialCourt.drive,adapter.TrialCourt.match_class,adapter.Recovery,adapter.finish_recovery,
         adapter.plan_mobile_fast)=saved

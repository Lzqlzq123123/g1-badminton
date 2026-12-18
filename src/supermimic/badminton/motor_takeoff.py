"""Local PPO adaptation around requested jumps, keeping ordinary gait intact."""
import torch
from torch import nn

from .motor_face import WIDTH


class Takeoff(nn.Module):
    """Add a full-body correction only around a requested takeoff or landing."""
    def __init__(self,width):
        super().__init__()
        if width<WIDTH+8:
            raise ValueError('Expected takeoff cues before the racket preview')
        self.net=nn.Sequential(nn.Linear(width,384),nn.ELU(),
                               nn.Linear(384,192),nn.ELU(),
                               nn.Linear(192,128),nn.ELU(),nn.Linear(128,29))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        phase=x[..., -WIDTH-8:-WIDTH]
        gate=(3.*(phase[...,3:4].clamp_min(0.).sqrt()-.04)).clamp(0.,1.)
        return gate*self.net(x)


def impulse(centre,previous,feet,goal,phase):
    """Reward the apex achievable from the measured whole-body upward speed.

    A folded leg can clear the floor without useful upward momentum. Score
    ascent of the mass before crediting clearance, then score braking on
    return. The target supplies cues only. There is no external vertical force.
    """
    push,air,land=phase[:,:3].unbind(1)
    speed=50.*(centre-previous)
    z=centre[:,2]
    vz=speed[:,2]
    peak=z+vz.clamp_min(0.).square()/19.62
    requested=goal[:,2]+goal[:,5].clamp_min(0.).square()/19.62
    low=feet[:,:2].amin(1)
    high=feet[:,:2].amax(1)
    def match(err,span):
        return 1./(1.+(err/span).square())
    speed_error=vz-goal[:,5]
    xy=(centre[:,:2]-goal[:,:2]).norm(dim=1)
    placement=.27+.73*match(xy,.41)
    support=match(high,.046)
    drive=(.5*match(peak-requested,.09)+.34*match(speed_error,.72)
           +.23*support*match(speed_error,.81)-.17*speed_error.abs().clamp_max(3.))
    height=match(z-goal[:,2],.096)
    clear=((low-.02)/.11).clamp(0.,1.)
    flight=.45*height+.81*clear*height+.24*match(speed_error,.82)
    settle=.33*height+.41*match(speed_error,.68)+.32*support
    return placement*(push*drive+air*flight+land*settle)

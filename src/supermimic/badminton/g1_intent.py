"""Place guided shots using live court positions and a bounded receiver target.

This experiment deliberately keeps the source shot times and families.
Placement changes the arm's requested output. Integration and the actual
intersection test do not see the requested target or its confidence.
"""
import numpy as np

from .video_flight import shoot,net_intersection


def court(xy,side):
    """Each player sees positive right and positive depth away from the net."""
    return (2*side-1)*np.asarray(xy)[:2][::-1]


def world(xy,side):
    return court(xy,side)


class Placement:
    def __init__(self,radius,seed,models=None):
        if not 0.<radius<=.65:
            raise ValueError('Placement radius must be positive and at most 65 cm')
        self.radius=radius
        self.seed=seed
        self.random=np.random.default_rng(seed)
        self.models=models
        self.log=[]

    @classmethod
    def load(cls,players,radius,seed,folder):
        if folder is None:
            return cls(radius,seed)
        from .intent_rl import IntentPolicy,HANDS
        policies=[]
        for p in players:
            name,=[k for k,hand in HANDS.items() if hand==p.hand]
            model=IntentPolicy.load(folder/(name+'.pt'))
            if name!=model.athlete:
                raise ValueError('Intent model identity does not match holding hand')
            policies.append(model)
        return cls(radius,seed,policies)

    def propose(self,e,goal,actors,previous,arrival):
        side=e['side']
        j=1-side
        if goal['side']!=j:
            raise ValueError('A return must be played to the opponent')
        own,opp=court(actors[side],side),court(actors[j],j)
        center=np.asarray(goal['point'],float)
        details=dict(side=side,own=own,opponent=opp)
        if self.models is not None:
            from .fine_intent import LABELS
            from .athletes import FAMILIES
            family=LABELS.get(e['category'])
            model=self.models[side]
            probs,zones=model.probabilities(own,opp,LABELS.get(previous))
            if family in FAMILIES:
                k=FAMILIES.index(family)
                zone=zones[k]
                details.update(family=family,family_probability=float(probs[k]))
            else:
                zone=(zones*probs[:,None,None]).sum(0)
                details['family']='unspecified'
            z=int(self.random.choice(9,p=zone.flatten()/zone.sum()))
            target=world(model.receiver_xy_m(*divmod(z,3)),j)
            delta=target-center[:2]
            details.update(zone=z,zone_probability=float(zone.ravel()[z]),receiver_zone_xy=target)
        else:
            angle=self.random.uniform(-np.pi,np.pi)
            delta=np.array([np.cos(angle),np.sin(angle)])
        norm=np.linalg.norm(delta)
        delta=delta*(self.radius/max(norm,self.radius))
        # Test the proposed trajectory, shrinking a request near the net.
        # This never changes the shuttle, nor bypasses its collision solver.
        dt=goal['time']-e['time']
        for scale in (1.,.5,.25,.0):
            wish=center+np.r_[scale*delta,0.]
            if scale==0.:
                break
            if not (.24<abs(wish[0])<6.7 and abs(wish[1])<2.59):
                continue
            velocity=shoot(wish-arrival,dt,steps=52)
            cross=net_intersection(np.asarray(arrival),velocity,np.asarray(dt))
            h=1.524+.026*(cross[1]/3.05)**2
            if abs(cross[1])<3.04 and cross[2]>h+.033:
                break
        details.update(scheduled=center,requested=wish,change_m=float(np.linalg.norm(wish-center)))
        return dict(goal,point=wish),details

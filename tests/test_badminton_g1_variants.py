from types import SimpleNamespace
import numpy as np
import pytest


def mock_pair():
    base=dict(point=[-3.1,-.55,1.05],home=[-3.65,-.48],lead=34,follow=57,
              side='near',hand='left',incoming=[-8.,.5,-2.],outgoing=[17.,2.,17.])
    alt=dict(base,role='/motions/wing_left',lead=63,follow=86)
    def motion(n,reach):
        x=np.zeros((n+1,36))
        x[:,1]=reach*np.sin(np.pi*np.linspace(0.,1.,n+1))**2
        return dict(q=x)
    return SimpleNamespace(names=['wing_left','slide_left'],docs=[base,alt],
                           book=[motion(91,.02),motion(149,.76)])


def test_move_if_the_actual_arrival_allows_it():
    from supermimic.badminton.g1_variants import Variants
    var=Variants(mock_pair(),1)
    hit=(.028,106,0,np.zeros(6))
    other=(.028,106,1,np.zeros(6))
    assert var.select([hit,other],43)[2]==1
    assert var.role[1]==0
    assert var.select([hit,other],44)[2]==0
    assert var.select([hit],0)[2]==0
    assert var.select([hit,(.021,105,1,other[3])],0)[2]==0
    assert var.select([hit,(.03,106,1,other[3])],0)[2]==0


def test_an_alternate_must_match_the_same_role_and_exit():
    from supermimic.badminton.g1_variants import Variants
    for change in [dict(point=[-3.1,-.6,1.05]),dict(home=[-3.66,-.48]),
                   dict(finish_home=[-2.15,.26]),dict(outgoing=[18.,2.,17.]),
                   dict(role='/motions/back_left'),dict(lead=20)]:
        p=mock_pair()
        p.docs[1].update(change)
        with pytest.raises(ValueError):
            Variants(p,1)


def test_fast_recovery_only_fills_unreachable_windows_from_same_skill():
    from supermimic.badminton.g1_variants import Variants
    p=mock_pair()
    p.docs[1].pop('role')
    p.docs[1].update(parent='/motions/wing_left',lead=23,follow=126,
                     retime=dict(offset=[0.,0.]))
    var=Variants(p,1)
    hit=(.024,100,0,np.zeros(6))
    fast=(.024,100,1,np.zeros(6))
    assert var.select([hit,fast],63) is hit
    assert var.select([fast],77) is fast
    assert var.select([fast],78) is None
    assert var.select([],0) is None
    assert var.role==[0,0]
    p.docs[1]['finish_home']=[-1.2,.28]
    with pytest.raises(ValueError):
        Variants(p,1)


def test_longer_variants_are_not_emergency_options():
    from supermimic.badminton.g1_variants import Variants
    assert Variants(mock_pair(),1).select([(.001,88,1,np.zeros(6))],0) is None

def test_alternate_entry_must_be_an_existing_stance_with_a_matching_exit():
    from supermimic.badminton.g1_variants import Variants
    p=mock_pair()
    p.names.insert(1,'front_left')
    p.book.insert(1,p.book[0])
    p.docs.insert(1,dict(p.docs[0],home=[-2.15,.26]))
    alt=p.docs[-1]
    alt.pop('role')
    alt.update(parent='/motions/wing_left',retime=dict(start=[-2.15,.26]),
               home=[-2.15,.26],finish_home=[-3.65,-.48])
    var=Variants(p,2)
    # The player filters by stance and by time before sending candidates.
    hit=(.014,104,2,np.zeros(6))
    other=(.069,114,1,np.zeros(6))
    assert var.role==[0,1,0]
    assert var.select([hit],41)==hit
    assert var.select([hit],42) is None
    assert var.select([hit,other],41)==other
    for change in (dict(retime={}),dict(home=[-2.35,.26],retime=dict(start=[-2.35,.26])),
                   dict(retime=dict(start=[-3.65,-.48])),dict(finish_home=[-2.15,.26]),
                   dict(point=[-3.1,.5,1.05])):
        p.docs[-1]={**alt,**change}
        with pytest.raises(ValueError):
            Variants(p,2)


def test_specialized_motor_cannot_move_the_hit_clock_or_change_the_task():
    from supermimic.badminton.g1_variants import confirm_stroke
    p=mock_pair()
    m=p.docs[0]
    q=np.zeros((92,36))
    q[:,3]=1.
    plan=dict(t=np.arange(92)*.01,q=q,v=np.zeros((92,35)),hits=np.zeros((92,8)),
              recoil=np.zeros((91,35)),steps=np.full(91,20),ctrl=np.zeros((91,29)),
              K=np.zeros((91,29,70)))
    plan['hits'][34,:4]=[1.,*m['point']]
    alt={k:v.copy() for k,v in plan.items()}
    alt['q'][20,1]=.34
    confirm_stroke(m,dict(m),plan,alt)
    for change in (dict(hand='right'),dict(lead=35),dict(follow=55),dict(home=[0.,0.]),
                   dict(finish_home=[-2.15,.26]),dict(incoming=[-7.,.5,-2.]),
                   dict(point=[-1.,.32,1.])):
        with pytest.raises(ValueError):
            confirm_stroke(m,dict(m,**change),plan,alt)
    for key in ('t','steps','q','hits','v','ctrl','K','recoil'):
        other=dict(alt)
        other[key]=alt[key][1:]
        with pytest.raises(ValueError):
            confirm_stroke(m,m,plan,other)
    for name,index in [('steps',31),('q',(0,1)),('hits',(18,0)),('hits',(34,2))]:
        other=dict(alt)
        other[name]=alt[name].copy()
        other[name][index]+=1
        with pytest.raises(ValueError):
            confirm_stroke(m,m,plan,other)


def test_emergency_pickup_is_a_new_physical_intercept_with_a_stable_policy_slot():
    from supermimic.badminton.g1_variants import Variants
    p=mock_pair()
    alt=p.docs[1]
    alt.pop('role')
    alt.update(point=[-2.7,-.32,.7],incoming=[-3.,.2,-3.],outgoing=[14.,0.,5.])
    with pytest.raises(ValueError):
        Variants(p,1)
    v=Variants(p,1,pickups=['slide_left'])
    assert v.role==[0,0] and v.pickups=={1}
    a=(.12,87,0,np.zeros(6))
    b=(.01,87,1,np.zeros(6))
    assert v.select([b],24) is b
    assert v.select([b],25) is None
    assert v.select([b,a],20) is a
    for key in ['wing_left','unknown_left']:
        with pytest.raises(ValueError):
            Variants(p,1,pickups=[key])
    for patch in (dict(home=[-2.15,.26]),dict(point=[-1.,-.32,.7]),
                  dict(point=[-2.9,-.35,float('nan')]),dict(finish_home=[-2.15,.26])):
        z=mock_pair()
        z.docs[1]=dict(alt,**patch)
        with pytest.raises(ValueError):
            Variants(z,1,pickups=['slide_left'])


def test_pickup_policy_uses_nearest_compatible_stance_not_a_new_network_input():
    from supermimic.badminton.g1_variants import Variants
    p=mock_pair()
    p.names.insert(1,'wide_left')
    p.book.insert(1,p.book[0])
    p.docs.insert(1,dict(p.docs[0],point=[-2.76,-.5,.9]))
    p.docs[-1].pop('role')
    p.docs[-1].update(point=[-2.68,-.48,.8])
    v=Variants(p,2,pickups=['slide_left'])
    assert v.role==[0,1,1]

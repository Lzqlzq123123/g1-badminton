import json

import numpy as np
import pytest


def test_retain_powered_jumps_and_ignore_running_oscillation():
    from supermimic.badminton.motor_airbank import windows
    feet=np.zeros((250,2))
    root=np.full(250,.68)
    feet[15:18]=.11
    feet[70:86]=[.19,.22]
    root[68:88]=.92
    feet[140:170,0]=.32
    feet[209:223]=.27
    root[208:224]=.98
    segments=windows(root,feet)
    assert len(segments)==2
    for (a,b),tick in zip(segments,[77,216],strict=True):
        assert a<tick-32 and b>tick+20
        assert 0<=a<b<=250


def test_augmented_poses_are_not_tactical_labels_or_real_servos(tmp_path):
    from supermimic.badminton.motor_airbank import export
    from supermimic.badminton.motor_ppo import provenance
    length=105
    x=np.zeros((length,35))
    x[:,0]=-3.
    x[:,1]=1.4
    x[:,2]=.75
    x[:,7]=.21
    x[:,21]=.17
    impact=np.arange(length,dtype=float)/length
    meta={'split':'train','index':201,'near':'lee_chong_wei',
          'far':'anonymous','side':'near','single_hand':'right'}
    src=tmp_path/'point_201_near.npz'
    np.savez(src,x=x,impact=impact,ctrl=np.ones(29))
    export(tmp_path,901,src,meta,'near','right',(4,99))
    info=tmp_path/'point_901.json'
    doc=json.loads(info.read_text())
    assert doc['fixture']==7
    assert doc['use']=='motion_only' and 'events' not in doc and 'far' not in doc
    for hand,side in [('left','near'),('right','far')]:
        assert provenance(info,hand,True)==side
        with np.load(tmp_path/f'point_901_{side}.npz') as archive:
            assert set(archive.files)=={'x','impact'}
            assert np.allclose(archive['impact'],impact[4:99])
            pose=archive['x']
        if hand=='left':
            assert np.allclose(pose[:,[0,1,13,28]],[-3.,-1.4,-.21,.17])
        else:
            assert np.allclose(pose[:,[0,1,7,21]],[3.,-1.4,.21,.17])
    with pytest.raises(ValueError):
        provenance(info,'left',False)
    doc['use']='intent'
    info.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        provenance(info,'left',True)


@pytest.mark.parametrize('split',['validation','test'])
def test_sealed_rallies_cannot_be_mirrored(tmp_path,split):
    from supermimic.badminton.motor_airbank import export
    with pytest.raises(ValueError):
        export(tmp_path,1,tmp_path/'absent.npz',{'split':split},'near','left',(0,80))
    assert not list(tmp_path.iterdir())

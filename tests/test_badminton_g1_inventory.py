import json
from pathlib import Path
import pytest


def put(folder,name,data='x'):
    folder.mkdir(exist_ok=True,parents=True)
    (folder/name).write_text(data)


def test_sources_follow_the_inference_path_and_detect_modified_results(tmp_path):
    from supermimic.badminton.g1_inventory import inventory,verify
    results=tmp_path/'runs'
    output=results/'guided'
    ref=results/'reference'
    put(ref,'reference.npz')
    put(ref,'metrics.json','{}')
    put(ref,'control.npz','unrelated')
    put(results,'pupil.pt')
    put(results/'targets','metrics.json','{}')
    cfg=dict(plans=[str(ref)],pupils=[str(results/'pupil.pt')],source=str(results/'targets'))
    put(output,'metrics.json',json.dumps(dict(config=cfg)))
    put(output,'pair.npz')
    index=inventory(tmp_path,results,{'1':'guided','2':'guided'})
    assert len(index['files'])==6
    assert 'runs/reference/control.npz' not in index['files']
    assert verify(tmp_path,index,'2')==[]
    (output/'pair.npz').write_text('y')
    (results/'pupil.pt').unlink()
    assert set(verify(tmp_path,index,'1'))=={'runs/guided/pair.npz','runs/pupil.pt'}
    with pytest.raises(KeyError):
        verify(tmp_path,index,'3')


def test_sources_include_only_the_service_actually_selected(tmp_path):
    from supermimic.badminton.g1_inventory import inputs
    m=dict(config=dict(near=[str(tmp_path/'serve')],far=[],service=str(tmp_path/'prefix')),
           service=dict(folder=str(tmp_path/'prefixdeep_left')))
    found=set(inputs(m))
    assert tmp_path/'prefixdeep_left/control.npz' in found
    assert tmp_path/'serve/control.npz' in found
    assert tmp_path/'prefixfront_right/control.npz' not in found

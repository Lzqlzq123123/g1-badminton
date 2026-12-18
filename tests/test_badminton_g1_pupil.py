import numpy as np
import pytest
import torch


def clip(n=12):
    rng=np.random.default_rng(6)
    q=rng.normal(0,.1,(n+1,36))
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    v=rng.normal(size=(n+1,35))
    return dict(q=q,v=v,K=rng.normal(size=(n,29,70)),ctrl=rng.normal(size=(n,29)))


def test_controller_context_has_no_clip_id_teacher_input_or_absolute_xy():
    from supermimic.badminton.g1_pupil import context
    c=clip()
    x=context(c['q'],c['v'])
    assert x.shape[0]==12
    c['q'][:,:2]+=[3.1,-.7]
    c['q'][::2,3:7]*=-1.
    np.testing.assert_allclose(x,context(c['q'],c['v']),atol=1.e-8)
    c['v'][8,13]+=.6
    assert np.max(abs(x-context(c['q'],c['v'])))>.01
    # Repeating the last reference may not leak a different clip across a seam.
    assert np.allclose(context(c['q'][-2:],c['v'][-2:]),context(c['q'],c['v'])[-1:])


def test_output_decomposes_feedforward_and_local_feedback_without_unit_change():
    from supermimic.badminton.g1_pupil import unpack,pack
    c=clip()
    pred=pack(c['q'],c['ctrl'],c['K'])
    assert pred.shape==(12,29*71)
    u,g=unpack(c['q'],pred)
    np.testing.assert_allclose(u,c['ctrl'],atol=1.e-10)
    np.testing.assert_allclose(g,c['K'],atol=1.e-10)


def test_pupil_reproduces_teacher_on_known_windows_and_reacts_to_state_errors():
    from supermimic.badminton.g1_pupil import Pupil,context,pack
    c=clip()
    x=torch.tensor(context(c['q'],c['v']),dtype=torch.float32)
    y=torch.tensor(pack(c['q'],c['ctrl'],c['K']),dtype=torch.float32)
    net=Pupil(x.shape[1],24)
    net.normalize(x,y)
    net.refit(x,y,1.e-9)
    u,g=net.infer(c['q'],c['v'])
    np.testing.assert_allclose(u,c['ctrl'],atol=1.e-4)
    np.testing.assert_allclose(g,c['K'],atol=1.e-4)
    assert np.linalg.norm(g[6]@np.ones(70)*.01)>.01


def test_eval_split_not_accepted_even_if_motion_file_exists(tmp_path):
    import json
    from supermimic.badminton.g1_pupil import source
    meta=tmp_path/'point_080.json'
    meta.write_text(json.dumps(dict(split='test')))
    (tmp_path/'metrics.json').write_text(json.dumps(dict(hand='left',training=dict(meta=str(meta)))))
    np.savez(tmp_path/'control.npz',**clip())
    with pytest.raises(ValueError,match='train'):
        source(tmp_path,'left')


def test_inference_replaces_both_teacher_fields_without_altering_physical_reference():
    from supermimic.badminton.g1_pupil import install
    a=clip()
    a.update(recoil=np.zeros((12,35)))
    b={k:v.copy() for k,v in a.items()}

    class Predictor:
        def infer(self,q,v):
            return q[:-1,7:]-1.,np.ones((len(q)-1,29,70))

    install([a],Predictor())
    np.testing.assert_array_equal(a['ctrl'],b['q'][:-1,7:]-1.)
    assert np.all(a['K']==1.)
    for k in ('q','v','recoil'):
        np.testing.assert_array_equal(a[k],b[k])


def test_stress_actuation_noise_is_paired_and_has_an_unperturbed_row():
    from supermimic.badminton.g1_pupil import perturbations
    v=perturbations(5,104,52,np.ones(29),.03,731)
    assert v.shape==(5,104,29) and np.all(v[0]==0.)
    assert np.count_nonzero(v[1:]) and abs(v).max()<=.03
    np.testing.assert_array_equal(v,perturbations(5,104,52,np.ones(29),.03,731))


def test_dynamics_correction_respects_individual_torque_budget_and_contracts():
    from supermimic.badminton.g1_calibrate import inverse_step
    rng=np.random.default_rng(21)
    B=rng.normal(size=(5,70,29))
    err=rng.normal(size=(5,70))
    span=np.linspace(.2,1.8,29)
    step=inverse_step(B,err,np.ones(70),span,.32)
    assert np.max(abs(step)/span)<.320001
    new=err+(B@step[:,:,None])[:,:,0]
    assert np.all(np.linalg.norm(new,axis=1)<np.linalg.norm(err,axis=1))


def test_recalibrate_near_rest_uses_no_teacher_motor_inputs():
    from supermimic.badminton.g1_skills import equilibrium
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_calibrate import fit
    from supermimic.badminton.g1_ddp import Model
    m,d,mot=build('left')
    q,u=equilibrium(m,mot,'left',[-3.65,-.48])
    sim=Model(m,mot,2)
    q=np.tile(q,(17,1))
    v=np.zeros((17,35))
    init=np.tile(u+.04,(16,1))
    ctrl,K,h=fit(sim,q,v,init,loops=4)
    assert np.isfinite(K).all() and K.shape==(16,29,70)
    assert h[-1]<h[0]*.01
    assert np.linalg.norm(ctrl-u)<.01


def test_high_precision_readout_survives_save_load_and_preserves_holdout(tmp_path):
    from supermimic.badminton.g1_pupil import Pupil,dataset
    c=clip()
    x,y=dataset([c],'cpu',torch.float64)
    assert x.dtype==y.dtype==torch.float64
    net=Pupil(x.shape[1],48).double()
    net.normalize(x,y)
    net.refit(x,y,1.e-9)
    path=tmp_path/'pupil.pt'
    state=dict(format=1,hand='right',inputs=x.shape[1],width=48,
               sources=['rally_a'],fitted=12,rows=12,policy=net.state_dict())
    torch.save(state,path)
    clone=Pupil.load(path,'right')
    assert clone.x_mean.dtype==torch.float64
    u,g=clone.infer(c['q'],c['v'])
    np.testing.assert_allclose(u,c['ctrl'],atol=2.e-9,rtol=0.)
    np.testing.assert_allclose(g,c['K'],atol=2.e-9,rtol=0.)
    with pytest.raises(ValueError,match='training split'):
        Pupil.load(path,'right',expected=dict(sources=['rally_a'],fitted=10,rows=12))
    with pytest.raises(ValueError,match='training split'):
        Pupil.load(path,'right',expected=dict(sources=['rally_b'],fitted=12,rows=12))

def test_role_adapters_touch_only_their_own_window_group():
    from supermimic.badminton.g1_pupil import install_pair
    class Constant:
        def __init__(self,c):
            self.c=c
        def infer(self,q,v):
            return q[:-1,7:]+self.c,np.full((len(q)-1,29,70),self.c)
    book=[clip(),clip(),clip()]
    install_pair(book,2,Constant(.2),Constant(.4))
    for d,v in zip(book,(.2,.2,.4),strict=True):
        np.testing.assert_allclose(d['ctrl']-d['q'][:-1,7:],v)
        np.testing.assert_allclose(d['K'],v)
    with pytest.raises(ValueError):
        install_pair(book,3,Constant(.1),Constant(.2))


def test_qr_readout_works_on_close_poses_without_a_normal_matrix():
    from supermimic.badminton.g1_pupil import Pupil,context,dataset
    torch.manual_seed(31)
    c=clip()
    x,y=dataset([c],'cpu',torch.float64)
    net=Pupil(x.shape[-1],24).double()
    net.normalize(x,y)
    x[4]=x[3]+1.e-6*(x[4]-x[3])
    hidden={k:t.clone() for k,t in net.layers.state_dict().items()}
    net.interpolate(x,y)
    with torch.no_grad():
        assert torch.max(abs(net(x)*net.y_std+net.y_mean-y))<1.e-7
        for k,v in net.layers.state_dict().items():
            torch.testing.assert_close(hidden[k],v)
    assert net.head.in_features==72


def test_qr_readout_rejects_conflicting_labels_and_low_precision():
    from supermimic.badminton.g1_pupil import Pupil,dataset
    x,y=dataset([clip()],'cpu',torch.float64)
    net=Pupil(x.shape[-1],24).double()
    net.normalize(x,y)
    with pytest.raises(ValueError):
        net.interpolate(x.float(),y.float())
    with pytest.raises(ValueError):
        Pupil(x.shape[-1],3).double().interpolate(x,y)
    saved=net.head.weight.detach().clone()
    x[7]=x[6]
    with pytest.raises(ValueError):
        net.interpolate(x,y)
    torch.testing.assert_close(saved,net.head.weight)


def test_temporal_windows_use_only_local_poses_with_no_carry_between_clips():
    from supermimic.badminton.g1_pupil import context,dataset,TEMPORAL
    a,b=clip(48),clip(23)
    x=context(a['q'],a['v'],temporal=True)
    assert x.shape==(48,len(TEMPORAL)*71)
    np.testing.assert_array_equal(x[:,:284],context(a['q'],a['v']))
    a['q'][0,12]+=.43
    a['v'][-1,12]-=.3
    y=context(a['q'],a['v'],temporal=True)
    assert np.max(abs(y[12]-x[12]))>.4 and np.max(abs(y[24]-x[24]))>.2
    a['q'][:,:2]-=[.5,.1]
    a['q'][::2,3:7]*=-1.
    pair,_=dataset([a,b],'cpu',torch.float64,temporal=True)
    np.testing.assert_allclose(pair.numpy()[:48],y,atol=1.e-10)
    np.testing.assert_array_equal(pair.numpy()[48:],context(b['q'],b['v'],temporal=True))


def test_compact_temporal_controller_roundtrip_is_bit_exact(tmp_path):
    from supermimic.badminton.g1_pupil import Pupil,dataset,compact_state
    c=clip(36)
    x,y=dataset([c],'cpu',torch.float64,temporal=True)
    net=Pupil(x.shape[1],12,temporal=True)
    net.normalize(x.float(),y.float())
    net.double()
    assert net.features(x).shape==(36,72)
    net.interpolate(x,y)
    u,g=net.infer(c['q'],c['v'])
    np.testing.assert_allclose(u,c['ctrl'],atol=1.e-8)
    np.testing.assert_allclose(g,c['K'],atol=1.e-8)
    with torch.no_grad():
        net.layers[1][0].weight[0,0]+=1.e-12
    state=compact_state(net)
    assert state['layers.1.0.weight'].dtype==torch.float64
    assert state['layers.0.0.weight'].dtype==torch.float32
    assert state['head.weight'].dtype==torch.float64
    path=tmp_path/'pupil.pt'
    torch.save(dict(format=1,hand='left',temporal=True,policy=state,
                    inputs=x.shape[1],width=12),path)
    copy=Pupil.load(path,'left')
    np.testing.assert_array_equal(net(x).detach().numpy(),copy(x).detach().numpy())
    for a,b in zip(net.infer(c['q'],c['v']),copy.infer(c['q'],c['v']),strict=True):
        np.testing.assert_array_equal(a,b)

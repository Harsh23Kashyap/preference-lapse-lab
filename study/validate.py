"""Independent reconstruction of physics, inference, choices and summaries."""
import hashlib,itertools,json,math,random
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
inputs_path=ROOT/'results/inputs.json';runs_path=ROOT/'results/runs.json'
inputs=json.loads(inputs_path.read_text());result=json.loads(runs_path.read_text());analysis=json.loads((ROOT/'results/analysis.json').read_text())
assert result['input_sha256']==hashlib.sha256(inputs_path.read_bytes()).hexdigest()
assert analysis['runs_sha256']==hashlib.sha256(runs_path.read_bytes()).hexdigest()
physics_steps=0;max_physics_error=0
for name in ('train','heldout'):
    generator=np.random.default_rng(20261212 if name=='train' else 20261213)
    assert len(inputs[name])==128
    for trajectory in inputs[name]:
        states=trajectory['states'];actions=trajectory['actions'];assert len(states)==len(actions)+1<=301
        assert states[0]==[-.5,0.0]
        strength=generator.uniform(.3,1);bias=generator.uniform(-.3,.3);held=0.0
        for tick,action in enumerate(actions):
            if trajectory['index']<16:
                if tick%25==0:held=generator.uniform(-1,1)
                expected_action=held
            else:expected_action=np.clip(strength*np.sign(states[tick][1]+bias*.02)+generator.normal(0,.2),-1,1)
            assert float(np.float32(expected_action))==action
        for state,action,next_state in zip(states,actions,states[1:]):
            x,v=state
            v=max(-.07,min(.07,v+max(-1,min(1,action))*.0015-.0025*math.cos(3*x)))
            x=max(-1.2,min(.6,x+v))
            if x==-1.2 and v<0:v=0
            error=max(abs(next_state[0]-x),abs(next_state[1]-v));max_physics_error=max(error,max_physics_error)
            assert error<2e-7,(trajectory['index'],error)
            physics_steps+=1
        state_array=np.array(states);raw=[state_array[:,0].min(),state_array[:,0].max(),np.abs(state_array[:,1]).mean()]
        assert np.allclose(raw,trajectory['raw_features'],atol=1e-12,rtol=0)
mean=np.mean([r['raw_features'] for r in inputs['train']],axis=0);std=np.std([r['raw_features'] for r in inputs['train']],axis=0)
assert np.allclose(mean,inputs['feature_mean']) and np.allclose(std,inputs['feature_std'])
for name in ('train','heldout'):
 for r in inputs[name]:assert np.allclose((np.array(r['raw_features'])-mean)/std,r['features'],atol=1e-12,rtol=0)
expected_pairs=sorted(itertools.combinations(range(128),2),key=lambda ij:hashlib.sha256(f'preference-lapse-v1:{ij[0]}:{ij[1]}'.encode()).hexdigest())[:128]
assert [list(p) for p in expected_pairs]==inputs['query_pairs']
expected_particles=np.random.default_rng(20261214).normal(size=(256,3));expected_particles/=np.linalg.norm(expected_particles,axis=1,keepdims=True)
particles=np.array(inputs['weight_particles']);assert np.array_equal(expected_particles,particles); assert particles.shape==(256,3) and np.allclose(np.linalg.norm(particles,axis=1),1)
train=np.array([r['features'] for r in inputs['train']]);test=np.array([r['features'] for r in inputs['heldout']]);delta=np.array([train[a]-train[b] for a,b in expected_pairs])
logistic=lambda z:np.clip(1/(1+np.exp(-np.clip(z,-700,700))),1e-12,1-1e-12)
def h(prob):
 p=np.clip(prob,1e-12,1-1e-12);return -(p*np.log2(p)+(1-p)*np.log2(1-p))
lookup={};query_checks=0
for run in result['runs']:
    key=(run['seed'],run['true_lapse'],run['arm']);assert key not in lookup;lookup[key]=run
    seed,rate,arm=key;lapse_index=(0,.1,.3).index(rate)
    true=np.random.default_rng(10000+seed).normal(size=3);true/=np.linalg.norm(true)
    assert np.allclose(true,run['true_weights'],atol=1e-12,rtol=0)
    uniforms=np.random.default_rng(20000+100*seed+lapse_index).random(20)
    schedule=np.random.default_rng(30000+seed).integers(0,128,20)
    rates=np.array([0,.1,.2,.3]) if arm=='mi_joint_lapse' else np.array([0.0])
    probabilities=logistic(3*particles@delta.T)[:,None,:]*(1-rates[None,:,None])+rates[None,:,None]/2
    posterior=np.ones((256,len(rates)));posterior/=posterior.sum()
    rewards=test@true;asked=[];assert len(run['trace'])==21
    for i,step in enumerate(run['trace']):
        assert step['round']==i
        if i:
            q=step['query_index'];asked.append(q)
            if arm=='random_softmax':assert q==int(schedule[i-1])
            else:
                mass=posterior.sum(axis=1)
                conditional=np.sum(posterior[:,:,None]*probabilities,axis=1)/mass[:,None]
                predictive=np.sum(mass[:,None]*conditional,axis=0)
                mi=h(predictive)-np.sum(mass[:,None]*h(conditional),axis=0)
                assert mi.max()-mi[q]<1e-12
                assert math.isclose(float(mi[q]),step['query_information'],abs_tol=1e-12)
                query_checks+=1
            p_true=float((1-rate)*logistic(3*delta[q]@true)+rate/2)
            response=bool(uniforms[i-1]<p_true)
            assert response==step['response_a'] and uniforms[i-1]==step['uniform']
            assert math.isclose(p_true,step['true_response_probability'],abs_tol=1e-12)
            posterior*=probabilities[:,:,q] if response else 1-probabilities[:,:,q]
            posterior/=posterior.sum()
        estimate=np.sum(posterior.sum(1)[:,None]*particles,axis=0)
        assert np.allclose(estimate,step['mean_weights'],atol=1e-12,rtol=0)
        selected=int(np.argmax(test@estimate));saved=step['selected_heldout']
        assert float((test@estimate).max()-(test@estimate)[saved])<1e-12
        regret=float((rewards.max()-rewards[saved])/np.ptp(rewards))
        assert math.isclose(regret,step['regret'],abs_tol=1e-12)
        assert math.isclose(float(posterior.sum(0)@rates),step['estimated_lapse'],abs_tol=1e-12)
    assert np.allclose(posterior,run['final_posterior'],atol=1e-12,rtol=0)
    assert run['repeated_queries']==20-len(set(asked))
assert len(lookup)==288
for row in analysis['rows']:
 rate=row['true_lapse'];diff=[lookup[(seed,rate,'mi_joint_lapse')]['trace'][-1]['regret']-lookup[(seed,rate,'mi_softmax')]['trace'][-1]['regret'] for seed in range(32)]
 assert math.isclose(sum(diff)/32,row['joint_minus_softmax_regret'],abs_tol=1e-12)
 assert row['joint_wins']==sum(d< -1e-12 for d in diff) and row['joint_losses']==sum(d>1e-12 for d in diff)
 assert row['ties']==sum(abs(d)<=1e-12 for d in diff)
 rng=random.Random(20261212);draws=sorted(sum(rng.choice(diff) for _ in diff)/32 for _ in range(10000))
 assert np.allclose([draws[249],draws[9749]],row['bootstrap_95'],atol=1e-12,rtol=0)
 for arm,summary in row['arms'].items():
  expected=[sum(lookup[(seed,rate,arm)]['trace'][i]['regret'] for seed in range(32))/32 for i in range(21)]
  assert np.allclose(expected,summary['mean_regret_curve'],atol=1e-12,rtol=0)
  assert math.isclose(expected[-1],summary['mean_final_regret'],abs_tol=1e-12)
  assert math.isclose(sum(lookup[(seed,rate,arm)]['trace'][-1]['estimated_lapse'] for seed in range(32))/32,summary['mean_estimated_lapse'],abs_tol=1e-12)
  assert sum(lookup[(seed,rate,arm)]['repeated_queries'] for seed in range(32))==summary['repeated_queries']
proof={'state':'pass','physics_steps':physics_steps,'max_one_step_scalar_physics_error':max_physics_error,'runs_reconstructed':len(lookup),'query_objectives_checked':query_checks,'posterior_rounds_checked':288*21,'analysis_sha256':hashlib.sha256((ROOT/'results/analysis.json').read_bytes()).hexdigest(),'inputs_sha256':hashlib.sha256(inputs_path.read_bytes()).hexdigest(),'runs_sha256':hashlib.sha256(runs_path.read_bytes()).hexdigest(),'limits':['Independent implementation of the registered simulation; not evidence about real humans.','Floating comparisons use1e-12 for objectives/posteriors and2e-7 for Gym float32 physics.']}
(ROOT/'results/validation.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))

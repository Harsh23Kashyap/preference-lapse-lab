"""Prospectively registered simulated-user reward-learning experiment."""
import hashlib
import itertools
import json
import platform
import subprocess
from pathlib import Path
import gymnasium as gym
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LAPSES=np.array([0,.1,.2,.3])
ARMS=('random_softmax','mi_softmax','mi_joint_lapse')

def entropy(p):
    p=np.clip(p,1e-12,1-1e-12)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)

def sigmoid(x):return np.clip(1/(1+np.exp(-np.clip(x,-700,700))),1e-12,1-1e-12)

def pool(seed):
    rng=np.random.default_rng(seed);env=gym.make('MountainCarContinuous-v0');trajectories=[]
    for index in range(128):
        env.reset(seed=seed+index);env.unwrapped.state=np.array([-.5,0],dtype=np.float32)
        states=[[-.5,0.0]];actions=[]
        strength=rng.uniform(.3,1);bias=rng.uniform(-.3,.3);held=0.0
        for tick in range(300):
            if index<16:
                if tick%25==0:held=rng.uniform(-1,1)
                action=held
            else:action=np.clip(strength*np.sign(states[-1][1]+bias*.02)+rng.normal(0,.2),-1,1)
            sent=np.array([action],dtype=np.float32)
            state,_,terminated,truncated,_=env.step(sent)
            actions.append(float(sent[0]));states.append(state.tolist())
            if terminated or truncated:break
        array=np.asarray(states,dtype=float)
        features=[float(array[:,0].min()),float(array[:,0].max()),float(np.abs(array[:,1]).mean())]
        trajectories.append({'index':index,'states':states,'actions':actions,'raw_features':features})
    env.close();return trajectories

def prepare():
    target=ROOT/'results/inputs.json'
    if target.exists():raise SystemExit('Inputs already exist; preserve frozen trajectories.')
    train=pool(20261212);test=pool(20261213)
    raw=np.array([r['raw_features'] for r in train]);mean=raw.mean(0);std=raw.std(0)
    assert np.all(std>=1e-8),std
    for group in (train,test):
        for row in group:row['features']=((np.array(row['raw_features'])-mean)/std).tolist()
    pairs=sorted(itertools.combinations(range(128),2),key=lambda ij:hashlib.sha256(f'preference-lapse-v1:{ij[0]}:{ij[1]}'.encode()).hexdigest())[:128]
    rng=np.random.default_rng(20261214);particles=rng.normal(size=(256,3));particles/=np.linalg.norm(particles,axis=1,keepdims=True)
    output={'train':train,'heldout':test,'feature_mean':mean.tolist(),'feature_std':std.tolist(),'query_pairs':pairs,'weight_particles':particles.tolist(),'gymnasium':gym.__version__,'numpy':np.__version__,'python':platform.python_version(),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    target.write_text(json.dumps(output,separators=(',',':'))+'\n')
    print('Prepared256CPUtrajectories and128querypairs; no simulated responses scored.',flush=True)

def information(posterior,probabilities):
    mass=posterior.sum(1)
    conditional=np.divide(np.einsum('kl,klq->kq',posterior,probabilities),mass[:,None],out=np.zeros((len(mass),probabilities.shape[2])),where=mass[:,None]>0)
    predictive=mass@conditional
    return entropy(predictive)-mass@entropy(conditional)

def run():
    target=ROOT/'results/runs.json'
    if target.exists():raise SystemExit('First outcomes exist; refusing overwrite.')
    input_path=ROOT/'results/inputs.json';inputs=json.loads(input_path.read_text())
    train=np.array([r['features'] for r in inputs['train']]);test=np.array([r['features'] for r in inputs['heldout']]);weights=np.array(inputs['weight_particles']);pairs=inputs['query_pairs']
    differences=np.array([train[a]-train[b] for a,b in pairs]);base=sigmoid(3*weights@differences.T)
    outputs=[]
    for seed in range(32):
        rng=np.random.default_rng(10000+seed);true=rng.normal(size=3);true/=np.linalg.norm(true)
        true_rewards=test@true;reward_range=float(np.ptp(true_rewards));assert reward_range>0
        for rate_index,rate in enumerate((0,.1,.3)):
            uniforms=np.random.default_rng(20000+100*seed+rate_index).random(20)
            random_schedule=np.random.default_rng(30000+seed).integers(0,128,size=20)
            true_prob=(1-rate)*sigmoid(3*differences@true)+rate/2
            for arm in ARMS:
                lapses=LAPSES if arm=='mi_joint_lapse' else np.array([0.0])
                probabilities=(1-lapses[None,:,None])*base[:,None,:]+lapses[None,:,None]/2
                posterior=np.full((256,len(lapses)),1/(256*len(lapses)))
                trace=[];asked=[]
                for round_no in range(21):
                    mean_weights=posterior.sum(1)@weights
                    selected=int(np.argmax(test@mean_weights))
                    regret=float((true_rewards.max()-true_rewards[selected])/reward_range)
                    step={'round':round_no,'selected_heldout':selected,'regret':regret,'mean_weights':mean_weights.tolist(),'estimated_lapse':float(posterior.sum(0)@lapses)}
                    if round_no:
                        step.update({'query_index':query_index,'response_a':response,'uniform':float(uniforms[round_no-1]),'true_response_probability':float(true_prob[query_index]),'query_information':query_information})
                    trace.append(step)
                    if round_no==20:break
                    if arm=='random_softmax':query_index=int(random_schedule[round_no]);query_information=None
                    else:
                        values=information(posterior,probabilities);query_index=int(np.argmax(values));query_information=float(values[query_index])
                    asked.append(query_index);response=bool(uniforms[round_no]<true_prob[query_index])
                    likelihood=probabilities[:,:,query_index] if response else 1-probabilities[:,:,query_index]
                    posterior*=likelihood;normalizer=posterior.sum();assert normalizer>0 and np.isfinite(normalizer);posterior/=normalizer
                outputs.append({'seed':seed,'true_lapse':rate,'true_weights':true.tolist(),'arm':arm,'trace':trace,'repeated_queries':20-len(set(asked)),'final_posterior':posterior.tolist()})
        print('Completed simulated user seed',seed,flush=True)
    output={'scope':'Finite simulated users and CPU trajectories, not real human feedback','input_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),'execution_code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'runs':outputs}
    target.write_text(json.dumps(output,separators=(',',':'))+'\n')
    print('Saved first288runs; no tuning or rerun.',flush=True)

if __name__=='__main__':
    import sys
    if '--prepare' in sys.argv:prepare()
    elif '--run' in sys.argv:run()
    else:raise SystemExit('Use --prepare or --run')

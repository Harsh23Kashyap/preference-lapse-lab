"""Reconstruct an actual downloaded browser exercise with independent NumPy."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'website/data.json').read_text());export=json.loads(Path(sys.argv[1]).read_text())
assert export['kind']=='visitor-local-exercise-not-study' and export['source_inputs_sha256']==data['inputs_sha256']
x=data['exercise'];weights=np.array(x['weight_particles']);train=np.array([r['features'] for r in x['train']]);pairs=x['query_pairs'];delta=np.array([train[a]-train[b] for a,b in pairs]);rates=np.array(export['lapse_grid'])
base=1/(1+np.exp(-x['beta']*weights@delta.T));p=(1-rates[None,:,None])*base[:,None,:]+rates[None,:,None]/2
posterior=np.full((256,len(rates)),1/(256*len(rates)))
def h(v):
 v=np.clip(v,1e-12,1-1e-12);return -v*np.log2(v)-(1-v)*np.log2(1-v)
for i,row in enumerate(export['history']):
 mass=posterior.sum(1);conditional=np.sum(posterior[:,:,None]*p,axis=1)/mass[:,None];values=h(mass@conditional)-mass@h(conditional);q=row['query_index'];assert values.max()-values[q]<1e-12
 assert row['round']==i+1 and row['pair']==pairs[q]
 posterior*=p[:,:,q] if row['choice']=='A' else 1-p[:,:,q];posterior/=posterior.sum()
 mean=posterior.sum(1)@weights;lapse=posterior.sum(0)@rates
 assert np.allclose(mean,row['posterior_mean']['mean'],atol=1e-12,rtol=0)
 assert abs(lapse-row['posterior_mean']['lapse'])<1e-12
assert np.allclose(mean,export['posterior_mean']['mean'],atol=1e-12,rtol=0)
print('Actual',export['model'],'browser export:',len(export['history']),'queries and posterior updates independently match.')

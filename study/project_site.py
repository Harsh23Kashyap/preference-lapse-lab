"""Project only checked simulation results and source-bound exercise inputs."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
a=json.loads((ROOT/'results/analysis.json').read_text());v=json.loads((ROOT/'results/validation.json').read_text());inputs=json.loads((ROOT/'results/inputs.json').read_text())
assert v['state']=='pass'
for name in ('analysis','inputs','runs'):
 assert hashlib.sha256((ROOT/f'results/{name}.json').read_bytes()).hexdigest()==v[name+'_sha256']
train=[]
for row in inputs['train']:
 indices=sorted(set(range(0,len(row['states']),3))|{len(row['states'])-1})
 train.append({'index':row['index'],'features':row['features'],'raw_features':row['raw_features'],'frames':[{'step':i,'position':row['states'][i][0],'velocity':row['states'][i][1]} for i in indices]})
output={'scope':'Finite simulated-user study, not real human feedback','analysis_sha256':v['analysis_sha256'],'inputs_sha256':v['inputs_sha256'],'rows':a['rows'],'exercise':{'weight_particles':inputs['weight_particles'],'query_pairs':inputs['query_pairs'],'train':train,'heldout_features':[r['features'] for r in inputs['heldout']],'lapse_grid':[0,.1,.2,.3],'beta':3,'max_responses':20},'limits':['The paired primary interval includes zero.','One simulator and a finite particle approximation.','Known response temperature; lapse grid includes the tested rates.','Visitor answers stay local and are not part of the saved study.']}
site=ROOT/'website';site.mkdir(exist_ok=True);(site/'data.json').write_text(json.dumps(output,separators=(',',':'))+'\n')
print('Checked simulation projection written.')

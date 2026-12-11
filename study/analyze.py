"""Registered paired-seed summaries; no post-hoc condition selection."""
import hashlib,json,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def bounds(values):
    rng=random.Random(20261212);n=len(values)
    draws=sorted(sum(rng.choice(values) for _ in values)/n for _ in range(10000))
    return [draws[249],draws[9749]]

def main():
    destination=ROOT/'results/analysis.json'
    if destination.exists():raise SystemExit('First analysis exists; refusing overwrite.')
    source=ROOT/'results/runs.json';runs=json.loads(source.read_text())['runs']
    assert len(runs)==288
    rows=[]
    for lapse in (0,.1,.3):
        groups={arm:sorted([r for r in runs if r['true_lapse']==lapse and r['arm']==arm],key=lambda r:r['seed']) for arm in ('random_softmax','mi_softmax','mi_joint_lapse')}
        assert all([r['seed'] for r in group]==list(range(32)) for group in groups.values())
        diff=[a['trace'][-1]['regret']-b['trace'][-1]['regret'] for a,b in zip(groups['mi_joint_lapse'],groups['mi_softmax'])]
        rows.append({'true_lapse':lapse,'primary':lapse==.3,'joint_minus_softmax_regret':sum(diff)/32,'bootstrap_95':bounds(diff),'joint_wins':sum(d< -1e-12 for d in diff),'joint_losses':sum(d>1e-12 for d in diff),'ties':sum(abs(d)<=1e-12 for d in diff),'arms':{arm:{'mean_regret_curve':[sum(r['trace'][i]['regret'] for r in group)/32 for i in range(21)],'mean_final_regret':sum(r['trace'][-1]['regret'] for r in group)/32,'mean_estimated_lapse':sum(r['trace'][-1]['estimated_lapse'] for r in group)/32,'repeated_queries':sum(r['repeated_queries'] for r in group)} for arm,group in groups.items()}})
    output={'scope':'Finite simulated users; no human or cross-environment generalization','runs_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'bootstrap_seed':20261212,'bootstrap_draws':10000,'rows':rows}
    destination.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(rows,indent=2))

if __name__=='__main__':main()

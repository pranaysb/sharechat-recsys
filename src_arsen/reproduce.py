"""Reproduce the final compliant solution. No network/submission operations.

python reproduce.py --data /path/to/sharechat
Run from an empty output directory containing these scripts. Needs CUDA GPU,
64GB host RAM and approximately 35GB free disk. GPU training may differ slightly
across drivers; exact original checkpoints remain in the private workspace.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);a=p.parse_args()
    for d in ['features','artifacts','submissions']:Path(d).mkdir(exist_ok=True)
    def run(script,args):
        cmd=[sys.executable,script]+args;print('RUN',cmd,flush=True);subprocess.run(cmd,check=True)
    run('row_features.py',['--data',a.data]);run('train_priors.py',[])
    cats=[('cat_priors',[]),('cat_rich',['--block','all','--depth','8','--rounds','3000']),
          ('cat_deep',['--depth','9','--rounds','2500']),
          ('cat_slow',['--depth','6','--lr','.03','--rounds','4000','--seed','17']),
          ('cat_seed17',['--seed','17']),('cat_seed123',['--seed','123'])]
    nns=[('dcn1',[]),('dcn_reg',['--dropout','.5','--width','256','--input-drop','.1','--weight-decay','.1','--lr','.0005'])]
    for name,seed in [('dcn_base','42'),('dcn_base17','17'),('dcn_base123','123')]:
        nns.append((name,['--block','base','--dropout','.4','--width','256','--weight-decay','.1','--lr','.0005','--seed',seed]))
    for name,args in cats:
        base=['--name',name,'--te','--ids']+args
        run('cat_train.py',base);run('cat_train.py',base+['--full'])
    for name,args in nns:
        base=['--name',name]+args
        run('neural_train.py',base);run('neural_train.py',base+['--full'])
    args=['--name','row_d5','--te','--depth','5','--lr','.03','--rounds','2200']
    run('row_train.py',args);run('row_train.py',args+['--full'])
    weights={name:.65/6 for name,_ in cats};weights.update({name:.25/5 for name,_ in nns});weights['row_d5']=.1
    Path('artifacts/final_weights.json').write_text(json.dumps(weights,indent=2))
    args=['--name','row_ensemble_v3','--weights-file','artifacts/final_weights.json','--data',a.data]
    run('blend.py',args);run('blend.py',args+['--test'])

if __name__=='__main__':main()

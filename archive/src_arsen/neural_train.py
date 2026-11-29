"""Original compact Deep & Cross model inspired by DCN-V2 (arXiv:2008.13535).

Only within-row inputs. Scaling fitted on outer training partition; fixed at inference.
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score,log_loss

class Network(nn.Module):
    def __init__(self,n,cardinalities,drop=.2,width=512,input_drop=0):
        super().__init__()
        self.emb=nn.ModuleList([nn.Embedding(c,min(24,max(3,int(c**.25)*3))) for c in cardinalities])
        size=n+sum(e.embedding_dim for e in self.emb)
        self.input_drop=nn.Dropout(input_drop)
        self.cross=nn.ModuleList([nn.Sequential(nn.Linear(size,64,bias=False),nn.Linear(64,size)) for _ in range(2)])
        self.deep=nn.Sequential(nn.Linear(size,width),nn.BatchNorm1d(width),nn.SiLU(),nn.Dropout(drop),
                                nn.Linear(width,256),nn.BatchNorm1d(256),nn.SiLU(),nn.Dropout(drop),
                                nn.Linear(256,128),nn.SiLU())
        self.out=nn.Linear(size+128,1)
        nn.init.constant_(self.out.bias,-3)
    def forward(self,x,c):
        x=self.input_drop(torch.cat([x]+[e(c[:,i]) for i,e in enumerate(self.emb)],dim=1))
        z=x
        for f in self.cross:z=z+x*f(z)*.1
        return self.out(torch.cat([z,self.deep(x)],dim=1)).squeeze(1)

def preprocess(X,cidx,fit=None,stats=None):
    C=np.nan_to_num(X[:,cidx],nan=-1).astype(np.int64)+1
    X=np.delete(X,cidx,axis=1)
    if stats is None:
        missing=np.flatnonzero(np.isnan(X[fit]).mean(0)>.005)
    else:missing=stats['missing']
    indicators=np.isnan(X[:,missing]).astype(np.float32)
    X=np.sign(X)*np.log1p(np.abs(X))
    if stats is None:
        mean=np.nanmean(X[fit],axis=0);std=np.nanstd(X[fit],axis=0)
        mean=np.nan_to_num(mean);std=np.maximum(np.nan_to_num(std),.02)
        stats={'mean':mean,'std':std,'missing':missing}
    X=(X-stats['mean'])/stats['std'];X=np.nan_to_num(X,nan=0,posinf=8,neginf=-8).clip(-8,8)
    return np.column_stack([X,indicators]),C,stats

def predict(model,X,C,idx):
    model.eval();out=[]
    with torch.no_grad():
        for s in range(0,len(idx),8192):
            ix=idx[s:s+8192]
            out.append(model(X[ix],C[ix]).sigmoid().cpu().numpy())
    return np.concatenate(out)

def run(a):
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    root=Path(a.features);out=Path(a.out);sch=json.loads((root/'schema.json').read_text())
    meta=pd.read_parquet(root/'train_meta.parquet',columns=['watched','feature1']);y=meta.watched.to_numpy(np.float32)
    v=(meta.feature1>=sch['cutoff']).to_numpy();fit=np.flatnonzero(~v);valid=np.flatnonzero(v)
    names=sch['base'] if a.block=='base' else sch['names'];cidx=[names.index(c) for c in sch['categories']]
    sel=[sch['names'].index(c) for c in names]
    cards=[max(sch['maps'][c].values())+2 for c in sch['categories']]
    raw=np.load(root/'train.npy',mmap_mode='r')[:,sel].copy()
    if a.full:
        conf=json.loads((out/f'{a.name}_validation.json').read_text());a.epochs=conf['best_epoch'];fit=np.arange(len(y))
    X,C,stats=preprocess(raw,cidx,fit=fit);del raw;gc.collect()
    np.savez(out/f'{a.name}_{"full" if a.full else "valid"}_scaler.npz',**stats)
    X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda');Y=torch.tensor(y,device='cuda')
    model=Network(X.shape[1],cards,drop=a.dropout,width=a.width,input_drop=a.input_drop).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    best=0;best_epoch=0;history=[]
    for epoch in range(1,a.epochs+1):
        tic=time.time();model.train();order=np.random.permutation(fit);loss_sum=0
        # Fixed decay schedule for reproducible refit without peeking at future labels.
        lr=a.lr*(.8**max(0,epoch-2))
        for group in opt.param_groups:group['lr']=lr
        for s in range(0,len(order),a.batch):
            ix=order[s:s+a.batch]
            if len(ix)<2:continue
            opt.zero_grad(set_to_none=True)
            logits=model(X[ix],C[ix]);loss=nn.functional.binary_cross_entropy_with_logits(logits,Y[ix])
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();loss_sum+=loss.item()*len(ix)
        if not a.full:
            pr=predict(model,X,C,valid);auc=roc_auc_score(y[valid],pr)
            print(epoch,loss_sum/len(fit),auc,'sec',time.time()-tic,flush=True)
            history.append({'epoch':epoch,'auc':auc,'loss':loss_sum/len(fit)})
            if auc>best:
                best=auc;best_epoch=epoch
                torch.save(model.state_dict(),out/f'{a.name}_valid.pt');np.save(out/f'{a.name}_valid.npy',pr)
            if epoch-best_epoch>=4:break
        else:print(epoch,loss_sum/len(fit),flush=True)
    if not a.full:
        (out/f'{a.name}_validation.json').write_text(json.dumps({'auc':best,'best_epoch':best_epoch,'history':history,'args':vars(a),'input_dim':X.shape[1],'cards':cards},indent=2))
    else:
        torch.save(model.state_dict(),out/f'{a.name}_full.pt');del X,C,Y;gc.collect();torch.cuda.empty_cache()
        raw=np.load(root/'test.npy',mmap_mode='r')[:,sel].copy();X,C,_=preprocess(raw,cidx,stats=stats);del raw
        X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda');pr=predict(model,X,C,np.arange(len(X)))
        check=predict(model,X,C,np.arange(99,-1,-1));np.testing.assert_allclose(check,pr[:100][::-1],rtol=1e-4,atol=1e-7)
        np.save(out/f'{a.name}_test.npy',pr)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',default='features');p.add_argument('--out',default='artifacts');p.add_argument('--name',default='dcn1');p.add_argument('--full',action='store_true');p.add_argument('--epochs',type=int,default=16);p.add_argument('--batch',type=int,default=2048);p.add_argument('--lr',type=float,default=.001);p.add_argument('--dropout',type=float,default=.25);p.add_argument('--seed',type=int,default=42);p.add_argument('--width',type=int,default=512);p.add_argument('--input-drop',type=float,default=0);p.add_argument('--weight-decay',type=float,default=.01);p.add_argument('--block',choices=['base','all'],default='all');run(p.parse_args())

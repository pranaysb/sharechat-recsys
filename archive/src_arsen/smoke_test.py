"""Synthetic-only release tests: never loads competition records."""
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from row_features import transform,EMB,CAT
from neural_train import Network

def main():
    rng=np.random.default_rng(7)
    num=['feature3','feature37','feature38','feature53','feature54','feature55','feature56']
    data={c:pa.array(rng.normal(size=3).astype('float32')) for c in num}
    maps={c:{'synthetic_a':0,'synthetic_b':1} for c in CAT}
    data.update({c:pa.array(['synthetic_a','synthetic_b',None]) for c in CAT})
    data.update({c:pa.array(rng.normal(size=(3,32)).tolist(),type=pa.list_(pa.float32())) for c in EMB})
    data['feature1']=pa.array(pd.date_range('2000-01-01',periods=3,freq='h'))
    t=pa.table(data);x,_,_=transform(t,num,maps)
    for i in range(3):
        one,_,_=transform(t.slice(i,1),num,maps)
        np.testing.assert_allclose(x[i],one[0],equal_nan=True,rtol=1e-6)
    torch.manual_seed(7);model=Network(12,[5,6]).eval()
    x=torch.randn(3,12);c=torch.tensor([[0,1],[2,3],[4,5]])
    with torch.no_grad():
        p=model(x,c)
        for i in range(3):torch.testing.assert_close(p[i:i+1],model(x[i:i+1],c[i:i+1]),rtol=1e-5,atol=1e-6)
    print('PASS: synthetic feature and neural prediction batch invariance. No competition data accessed.')

if __name__=='__main__':main()

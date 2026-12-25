import numpy as np, pandas as pd
d=pd.read_csv('data/transform_transfer.csv',float_precision='round_trip')
assert len(d)==12544 and d.groupby(['prompt','seed']).size().eq(32).sum()==392 and d.prompt.nunique()==199
assert (d.target_read.eq(1)&d.distance.le(.017252)).eq(d.target_accepted).all() and not d.exact_rgb.any()
g=500*(d.issuer.str[1].astype(int)-d.source.str[1].astype(int)).abs()
m={c:d.condition.eq(c) for c in d.condition.unique()}
m['all']=m['sibling']|m['withheld']
for c in ['all','sibling','withheld']:
 m[c+'_adjacent']=m[c]&(g==500)
 m[c+'_farther']=m[c]&(g>500)
for i in [500,1000,1500,2000]:m['gap_'+str(i)]=m['all']&(g==i)
w=np.random.default_rng(42).multinomial(199,[1/199]*199,size=2000)
a={}
def check(v,r,p):
 f=v[np.isfinite(v)]
 bounds=np.quantile(f,[.025,.975]) if len(f) else [np.nan]*2
 np.testing.assert_allclose([p,*bounds],[getattr(r,'pct',getattr(r,'difference_pp',None)),r.low95,r.high95],equal_nan=True,atol=1e-9)
 assert 2000-len(f)==r.undefined_draws
for i in d.issuer.unique():
 for j in d.source.unique():m[i+" to "+j]=d.issuer.eq(i)&d.source.eq(j)
for r in pd.read_csv(('data/rates.csv')).itertuples():
 t=d[m[r.group]].groupby('prompt').target_read.agg(['size','sum'])
 t['ok']=d[m[r.group]].groupby('prompt').target_accepted.sum()
 assert tuple(t.sum())==(r.attempts,r.readable,r.accepted)
 u=w@t.to_numpy()
 j=int(r.denominator=='readable')
 with np.errstate(invalid='ignore'):v=100*u[:,2]/u[:,j]
 check(v,r,100*r.accepted/t.sum().iloc[j] if t.sum().iloc[j] else np.nan)
 a[r.group,r.denominator]=(v,r.pct)
for r in pd.read_csv(('data/contrasts.csv')).itertuples():
 x,p=a[r.left,r.denominator];y,s=a[r.right,r.denominator]
 check(x-y,r,p-s)
e=d[m['all']&d.target_accepted.eq(1)]
assert (len(e),e.prompt.nunique(),e.groupby(['prompt','seed']).ngroups)==(21,8,9)
print('Verified rates',len(a),'and contrasts')

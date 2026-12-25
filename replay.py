"""Run from the repository root with Python 3.12, without -O."""
from pathlib import Path
import hashlib, json
import pandas as pd
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

if not __debug__:
    raise RuntimeError('Run without -O to enable consistency checks.')
data = Path('data')
for line in Path('SHA256SUMS').read_text().splitlines():
    digest, path = line.split('  ', 1)
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path

def table(name):
    return pd.read_csv(data / (name + '.csv'), float_precision='round_trip')

records = json.loads((data/'registry.json').read_bytes())
public = Ed25519PublicKey.from_public_bytes(bytes.fromhex((data/'issuer.hex').read_text()))
protocol = hashlib.sha256((data/'protocol.json').read_bytes()).hexdigest()
assert len(records) == 1568
for handle,(rec,sig) in records.items():
    public.verify(bytes.fromhex(sig), json.dumps(rec,sort_keys=True,separators=(',',':')).encode())
    assert handle == rec['handle'] and rec['protocol'] == protocol
print('Verified 1,568 signed records and protocol bindings.')

initial, extra = table('decisions'), table('transform_transfer')
assert len(initial)==6272 and len(extra)==12544
d=pd.concat([initial,extra],ignore_index=True)
for r in d.itertuples():
    issued=records[r.issued][0]
    assert issued['state']==r.issuer and issued['sample']==r.sample_id
    known=r.decoded in records
    exact=known and records[r.decoded][0]['rgb']==r.query_rgb
    ok=known and (exact or r.distance<=0.017252)
    assert known==r.known and exact==r.exact_rgb and ok==r.accepted
    assert (r.issued==r.decoded)==r.target_read and (ok and r.target_read)==r.target_accepted
print(d.groupby('condition').agg(attempts=('issued','size'),reads=('target_read','sum'),accepted=('target_accepted','sum')))
x=d[d.condition.isin(['sibling','withheld'])]
assert (len(x),x.target_read.sum(),x.target_accepted.sum())==(6272,6066,21)
print('Fidelity means',table('quality').mean(numeric_only=True))
p=table('heldout_predictions').query("collection=='complete_matched'")
assert len(p)==9800
p=p[p.true_state!='M3'].copy()
p['accuracy']=p.true_state==p.predicted_state
print('Passive accuracy per fit',p.groupby('classifier').accuracy.mean())
for name,metric in [('occlusion','success'),('color','target_pass')]:
    print(name,table(name).groupby('arm')[metric].sum())
c=pd.concat([table('carrier49'),table('carrier50')])
assert len(c)==1792
print(c.groupby(['method','condition']).exact.sum().unstack())

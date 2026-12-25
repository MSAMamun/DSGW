def carriers34():
    import numpy as np
    # Orthonormal under spatial mean, zero DC. Fixed public codebook.
    freq=[(u,v) for u in range(1,25) for v in range(1,25) if 14**2<=u*u+v*v<=24**2]
    uv=np.asarray(freq)[np.random.default_rng(42).permutation(len(freq))[:136]]
    c=np.sqrt(2)*np.cos(np.pi*np.arange(25)[:,None]*(np.arange(64)+.5)/64)
    a=c[uv[:,0],:,None]*c[uv[:,1],None,:]
    np.testing.assert_allclose(a.reshape(136,-1)@a.reshape(136,-1).T/4096,np.eye(136),atol=1e-12)
    return a.astype('float32')

def codec34():
    import numpy as np
    pos=np.arange(1,18)
    data=pos[(pos & (pos-1))!=0]-1
    parity=np.array([1,2,4,8,16])
    H=((pos[:,None]&parity)>0).astype(int)
    def encode(bits):
        x=np.zeros((8,17),int)
        x[:,data]=bits.reshape(8,12)
        x[:,parity-1]=(x@H)%2
        return x.ravel()
    def decode(code):
        x=code.reshape(8,17).copy()
        synd=((x@H)%2)@parity
        ok=np.where((synd>0)&(synd<=17))[0]
        x[ok,synd[ok]-1]^=1
        return x[:,data].ravel(),bool((synd>17).any())
    b=np.random.default_rng(34).integers(2,size=96)
    for j in range(137):
        a=encode(b)
        if j<136:a[j]^=1
        r,bad=decode(a)
        assert not bad and np.array_equal(b,r)
    return encode,decode

import io,zipfile,hashlib,importlib.metadata as md,importlib.util,json,sys,platform
from pathlib import Path
import numpy as np,pandas as pd,cv2,pywt,PIL
from scipy.ndimage import uniform_filter
from PIL import Image,ImageFilter
sha=lambda b:hashlib.sha256(b).hexdigest()
dist=md.distribution('invisible-watermark')
assert dist.version=='0.2.0'
def backend(name):
 path=dist.locate_file('imwatermark/'+name+'.py')
 spec=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 return m
methods={'DSGW-carrier':None,'dwtDct':backend('maxDct').EmbedMaxDct,'dwtDctSvd':backend('dwtDctSvd').EmbedDwtDctSvd}
out=Path('results49');out.mkdir(exist_ok=True)
source=next(p for p in Path('.').glob('*43A*zip') if sha(p.read_bytes())=='ceb317362d5f80c5032ba21150c034fe7cc8b7204226d21c15c8a94b8e4bbe30')
z=zipfile.ZipFile(source);d=pd.read_csv(z.open('inventory.csv')).dropna(subset=['prompt','state'])
d=d[d.file.str.startswith('P')].sort_values(['prompt','state'])
assert len(d)==64 and d.groupby('prompt').state.nunique().eq(4).sum()==16
encode,decode=codec34();bank=carriers34().reshape(136,-1)
def embed(x,b,cls):
 if cls:return cls(list(b),wmLen=96).encode(x[:,:,::-1].copy())[:,:,::-1].copy()
 tile=((2*encode(b.astype(int))-1).astype('f')@bank).reshape(64,64)/np.sqrt(136.)
 return np.rint(x.astype(float)+3*np.tile(tile,(8,8))[:,:,None]).clip(0,255).astype('uint8')
def read(x,cls):
 if cls:return np.asarray(cls(watermarks=[],wmLen=96).decode(x[:,:,::-1].copy()),int),False
 y=(x.astype('f')/255)@np.array([.299,.587,.114],dtype='f')
 hp=y-uniform_filter(y,5,mode='constant')/uniform_filter(np.ones_like(y),5,mode='constant')
 return decode(((hp.reshape(8,64,8,64).mean((0,2)).flatten()@bank.T)>0).astype(int))
def ssim(x,y):
 f=lambda a:uniform_filter(a,(7,7,1))
 x=x.astype(float);y=y.astype(float);a=f(x);b=f(y)
 return (((2*a*b+6.5025)*(2*49/48*(f(x*y)-a*b)+58.5225))/((a*a+b*b+6.5025)*(49/48*(f(x*x)+f(y*y)-a*a-b*b)+58.5225)))[3:-3,3:-3].mean()
def variants(y):
 im=Image.fromarray(y)
 yield 'clean',y
 for q in [90,70]:
  buf=io.BytesIO();im.save(buf,'JPEG',quality=q,subsampling=2)
  yield 'JPEG'+str(q),np.array(Image.open(buf))
 resize=lambda im,n:im.resize((n,n),Image.Resampling.BICUBIC)
 yield 'resize',np.array(resize(resize(im,384),512))
 yield 'crop',np.array(resize(im.crop((32,32,480,480)),512))
 yield 'blur',np.array(im.filter(ImageFilter.GaussianBlur(1)))
rows=[]
for i,r in enumerate(d.itertuples()):
 data=z.read('sources/'+r.file);assert sha(data)==r.sha256
 x=np.array(Image.open(io.BytesIO(data)).convert('RGB'));assert x.shape==(512,512,3)
 h=hashlib.sha256(('Cell49-v1/'+r.file).encode()).digest()[:12]
 b=np.unpackbits(np.frombuffer(h,np.uint8))
 for method,cls in methods.items():
  y=embed(x,b,cls)
  psnr=10*np.log10(255**2/np.mean((x.astype(float)-y)**2))
  score=ssim(x,y)
  if i<4:Image.fromarray(y).save(out/(method+'_'+r.file))
  for condition,q in [('negative',x),*variants(y)]:
   pred,bad=read(q,cls);assert pred.shape==(96,)
   rows.append(dict(prompt=r.prompt,state=r.state,payload=h.hex(),method=method,condition=condition,
       exact=int(not bad and np.array_equal(pred,b)),invalid=int(bad),bit_agreement=(pred==b).mean(),decoded=np.packbits(pred.astype('uint8')).tobytes().hex(),psnr=psnr,ssim=score,query_sha=sha(q.tobytes())))
 if i%8==7:print(i+1,flush=True)
t=pd.DataFrame(rows);t.to_csv(out/'measurements.csv',index=False)
print(t.groupby(['method','condition']).exact.sum())
print(t[t.condition=='clean'].groupby('method')[['psnr','ssim']].mean())
(out/'versions.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,pillow=PIL.__version__,scipy=md.version('scipy'),pandas=pd.__version__,pywt=pywt.__version__,invisible_watermark=dist.version,modules={n:sha(dist.locate_file('imwatermark/'+n+'.py').read_bytes()) for n in ['maxDct','dwtDctSvd']}),indent=2))

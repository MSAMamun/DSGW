from pathlib import Path
import numpy as np,pandas as pd,cv2,onnxruntime as ort
import hashlib,io,zipfile,sys,json,scipy,PIL,urllib.request
from PIL import Image,ImageFilter
from scipy.ndimage import uniform_filter
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path(__file__).resolve().parent
weights=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'.cache/DSGW_Q'
weights.mkdir(exist_ok=True,parents=True)
hashes={'encoder_Q':'19b3d1b25836130ffd78775a8f61539f993375d1823ef0e59ba5b8dffb4f892d','decoder_Q':'ee3268f057c9dabef680e169302f5973d0589feea86189ed229a896cc3aa88df'}
def model(n):
 p=weights/(n+'.onnx')
 if not p.exists():
  data=urllib.request.urlopen('https://cai-watermark.adobe.net/watermarking/trustmark-models/'+p.name,timeout=300).read()
  assert sha(data)==hashes[n]
  p.write_bytes(data)
 assert sha(p.read_bytes())==hashes[n]
 opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
 return ort.InferenceSession(str(p),sess_options=opts,providers=['CPUExecutionProvider'])
enc,dec=map(model,hashes)
def prepare(a,n):
 return (np.array(Image.fromarray(a).resize((n,n),Image.Resampling.BILINEAR),dtype='f').transpose(2,0,1)[None]/255*2-1).copy()
def embed(x,b):
 a=prepare(x,256)
 y=enc.run(None,dict(zip([i.name for i in enc.get_inputs()],[a,np.pad(b,(0,4)).astype('f')[None]])))[0]
 assert np.isfinite(y).all()
 r=np.clip(y,-1,1)-a
 r-=r.mean(axis=(2,3),keepdims=True)
 r=cv2.resize(r[0].transpose(1,2,0),(512,512),interpolation=cv2.INTER_LINEAR)
 return (np.clip(r+x/127.5-1,-1,1)*127.5+127.5).astype('uint8')
def read(q):
 i=dec.get_inputs()[0]
 assert i.shape[2]==i.shape[3]
 y=dec.run(None,{i.name:prepare(q,i.shape[2])})[0].flatten()
 assert len(y)==100 and np.isfinite(y).all()
 return (y>0).astype('uint8')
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
src=next((root.parent/'archives').glob('*43A*zip'))
assert sha(src.read_bytes())=='ceb317362d5f80c5032ba21150c034fe7cc8b7204226d21c15c8a94b8e4bbe30'
z=zipfile.ZipFile(src)
d=pd.read_csv(z.open('inventory.csv'))
d=d[d.file.str.startswith('P')].sort_values(['prompt','state'])
prev=pd.read_csv(root.parent/'cell49/results49/measurements.csv')
print('Decoder input',dec.get_inputs()[0].shape,flush=True)
for i,r in enumerate(d.itertuples()):
 data=z.read('sources/'+r.file);assert sha(data)==r.sha256
 x=np.array(Image.open(io.BytesIO(data)).convert('RGB'))
 h=hashlib.sha256(('Cell49-v1/'+r.file).encode()).digest()[:12]
 b=np.unpackbits(np.frombuffer(h,np.uint8))
 prior=prev[prev.payload==h.hex()]
 assert len(prior)==21 and prior[prior.condition=='negative'].query_sha.eq(sha(x.tobytes())).all()
 y=embed(x,b)
 err=np.mean((x.astype(float)-y)**2)
 score=ssim(x,y)
 if i<4:Image.fromarray(y).save(root/('TrustMarkQ_'+r.file))
 for c,q in [('negative',x),*variants(y)]:
  pred=read(q)
  rows.append(dict(prompt=r.prompt,state=r.state,payload=h.hex(),method='TrustMark Q',condition=c,
   exact=int(np.array_equal(pred[:96],b)),invalid=0,bit_agreement=(pred[:96]==b).mean(),decoded=np.packbits(pred[:96]).tobytes().hex(),psnr=10*np.log10(255**2/err),ssim=score,query_sha=sha(q.tobytes()),pad_errors=int(pred[96:].sum())))
 if i%8==7:print(i+1,flush=True)
t=pd.DataFrame(rows)
assert len(t)==448
t.to_csv(root/'measurements.csv',index=False)
print(t.groupby('condition')[['exact','bit_agreement','psnr','ssim']].mean())
(root/'run.json').write_text(json.dumps(dict(weights=hashes,python=sys.version,numpy=np.__version__,pandas=pd.__version__,opencv=cv2.__version__,ort=ort.__version__,pillow=PIL.__version__,scipy=scipy.__version__,strength=1,decoder=dec.get_inputs()[0].shape,mode='raw 96 plus four zeros, 96 scored'),indent=2))

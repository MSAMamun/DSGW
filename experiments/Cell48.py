def repair48(original,revision,digest):
    import json,os,shutil,tempfile,time
    from pathlib import Path
    expected='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
    name='pytorch_model.bin'
    configs=['config.json','preprocessor_config.json']
    def valid(p):
        if not p.is_file():return False
        h=digest(p)
        print(p,round(p.stat().st_size/2**20,2),'MiB',h,flush=True)
        return h==expected
    def config_ok(p):
        try:
            a=json.loads(p.read_bytes())
            if p.name=='config.json':
                return a['model_type']=='clip' and a['vision_config']['patch_size']==32 and a['vision_config']['image_size']==224 and a['projection_dim']==512
            return len(a['image_mean'])==len(a['image_std'])==3
        except (ValueError,KeyError,OSError,TypeError):return False
    safe=original.parent/(revision+'_cell48R')
    safe.mkdir(parents=True,exist_ok=True)
    for folder in [safe,original]:
        if valid(folder/name) and all(config_ok(folder/f) for f in configs):return folder
    def acquire(f):
        import requests
        url='https://huggingface.co/openai/clip-vit-base-patch32/resolve/'+revision+'/'+f
        for attempt in range(3):
            tmp=None
            try:
                print('Fetching',f,'attempt',attempt+1,flush=True)
                with requests.get(url,params={'download':'true','request':str(time.time_ns())},stream=True,timeout=(20,100)) as r:
                    r.raise_for_status()
                    with tempfile.TemporaryDirectory(dir=safe) as stage:
                        tmp=Path(stage)/f
                        with tmp.open('wb') as stream:
                            for i,block in enumerate(r.iter_content(4*2**20),1):
                                stream.write(block)
                                if i%32==0:print(stream.tell()//2**20,'MiB',flush=True)
                        if not (valid(tmp) if f==name else config_ok(tmp)):raise ValueError('Verification failed')
                        os.replace(tmp,safe/f)
                return
            except (requests.RequestException,ValueError) as err:
                print(type(err).__name__,getattr(getattr(err,'response',None),'status_code',''))
                if attempt<2:time.sleep(2**attempt)
        raise RuntimeError('Could not fetch verified '+f+'. Enable Kaggle Internet or attach a complete pinned CLIP folder.')
    candidates=[original,Path.home()/'.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots'/revision]
    candidates.extend(p.parent for p in Path('/kaggle/input').rglob(name) if 575*2**20<p.stat().st_size<580*2**20)
    local=next((p for p in candidates if (p/name).is_file() and valid(p/name)),None)
    if local and all(config_ok(local/f) for f in configs):return local
    for f in configs:
        source=next((p/f for p in candidates if config_ok(p/f)),None)
        if source:shutil.copyfile(source,safe/f)
        elif not config_ok(safe/f):acquire(f)
    if not valid(safe/name):
        if shutil.disk_usage(safe).free<610*2**20:raise RuntimeError('Need at least 610 MiB free for a separate verified copy.')
        if local:shutil.copyfile(local/name,safe/name)
        else:acquire(name)
    if not valid(safe/name):raise RuntimeError('CLIP SHA-256 mismatch. Model loading stopped.')
    return safe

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

def inputs48(w,base):
    import base64,zlib,io,hashlib,zipfile
    import pandas as pd,numpy as np
    from PIL import Image
    sha=lambda b:hashlib.sha256(b).hexdigest()
    labels=zlib.decompress(base64.b64decode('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'))
    assert sha(labels)=='d6ae44bacab04161683499aa07f94b2b215a71de4b1f819c1b97f76fcf5b55e3'
    key=zlib.decompress(base64.b64decode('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'))
    d=pd.read_csv(io.BytesIO(key)).merge(pd.read_csv(io.BytesIO(labels)),on='case',validate='1:1')
    assert len(d)==64 and d.prompt.nunique()==32 and d.groupby('sample_id').arm.nunique().eq(2).all()
    imgs={}
    def add(case,b):
        a=np.array(Image.open(io.BytesIO(b)).convert('RGB'))
        assert a.shape==(512,1024,3)
        pair=np.split(a,2,1)
        r=d.loc[d.case.eq(case)].iloc[0]
        if all(sha(b'RGB512x512'+x.tobytes())==v for x,v in zip(pair,[r.release_rgb,r.candidate_rgb])):imgs[case]=pair
    for folder in [w,base]:
        for p in folder.rglob('*47R*.zip'):
            if len(imgs)==64:break
            if sha(p.read_bytes()) not in {'8b58402e535f30d943570c6e677f20b4a692cef5e7ad9aa0e504b4c0c7c58b9a','4eea36e6ee6064c3d728736901fc2b28019009025caa911e19a356197236757b'}:continue
            with zipfile.ZipFile(p) as z:
                for c in d.case:
                    fn=c+'.png'
                    add(c,z.read(fn if fn in z.namelist() else 'review/'+fn))
        if len(imgs)<64:
            for p in folder.rglob('Q001.png'):
                for c in d.case:
                    f=p.with_name(c+'.png')
                    if f.exists():
                        try:add(c,f.read_bytes())
                        except (AssertionError,OSError):pass
    if len(imgs)!=64:raise FileNotFoundError(f'{len(imgs)}/64 pairs verified. Attach Cell47R Review or Research ZIP or extracted Q001-Q064 PNGs.')
    print('Verified 64 pairs and frozen labels')
    return d,imgs,labels

def registry48(w,base,d):
    import zipfile,json,io,hashlib,numpy as np
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    seal='9fdec4938e83f148dac3442f56b7187ccd897dfc0a140428e895bb8c2c6e518d'
    sha=lambda b:hashlib.sha256(b).hexdigest()
    def find():
        for folder in [w,base]:
            for p in folder.rglob('*.zip'):
                if not ('44' in p.name or 'seal' in p.name.lower() or 380e6<p.stat().st_size<630e6):continue
                if not zipfile.is_zipfile(p):continue
                with zipfile.ZipFile(p) as f:
                    if 'registry.json' in f.namelist() and sha(p.read_bytes())==seal:return p
                    for name in f.namelist():
                        if name.endswith('sealed.zip'):
                            b=f.read(name)
                            if sha(b)==seal:return io.BytesIO(b)
    p=find()
    if p is None:return {}
    with zipfile.ZipFile(p) as f:
        pub=Ed25519PublicKey.from_public_bytes(f.read('issuer.pub'))
        reg=json.loads(f.read('registry.json'))
        assert len(reg)==1568
        refs={}
        for h,(rec,sig) in reg.items():
            pub.verify(bytes.fromhex(sig),json.dumps(rec,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            assert rec['handle']==h and rec['protocol']=='0c6ab1c689566530c1e6c14b4f9ee0717ec217b3131489d94744e6c56377dab3'
        for r in d.drop_duplicates('issued').itertuples():
            h=r.issued;rec=reg[h][0]
            assert (rec['sample'],rec['rgb'],rec['state'])==(r.sample_id,r.release_rgb,r.issuer)
            b=f.read('refs/'+h+'.bin');assert sha(b)==rec['patch']
            refs[h]=np.frombuffer(b,dtype='<f8').reshape(49,768)
        return refs

def summary48(t):
    import numpy as np,pandas as pd
    a=t[t.arm=='color'].set_index('prompt').sort_index()
    b=t[t.arm=='brightness'].set_index('prompt').loc[a.index]
    assert len(a)==len(b)==32 and a.sample_id.equals(b.sample_id)
    rows=[]
    for label,idx in [('all',a.index),('eligible',a.index[a.mask_pixels>0]),('clear',a.index[a.label=='changed']),('uncertain',a.index[a.label=='uncertain']),('no_region',a.index[a.mask_pixels==0])]:
        n=len(idx);w=np.random.default_rng(42).multinomial(n,[1/n]*n,size=2000)
        for metric in ['target_read','image_pass','target_pass','image_reject_given_read']:
            values=[]
            for arm,sub in [('color',a.loc[idx]),('brightness',b.loc[idx])]:
                if metric=='image_reject_given_read':
                    num=(sub.target_read & ~sub.image_pass).to_numpy(int);den=sub.target_read.to_numpy(int)
                else:num=sub[metric].to_numpy(int);den=np.ones(n,int)
                with np.errstate(invalid='ignore'):
                    pct=100*num.sum()/den.sum();v=100*(w@num)/(w@den)
                values.append((pct,v))
                def save(name,point,draws,x,y):
                    valid=draws[np.isfinite(draws)]
                    lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
                    rows.append([label,n,metric,name,x,y,point,lo,hi,2000-len(valid)])
                save(arm,pct,v,num.sum(),den.sum())
            save('color_minus_brightness',values[0][0]-values[1][0],values[0][1]-values[1][1],None,None)
    return pd.DataFrame(rows,columns='subset pairs metric arm numerator denominator pct_or_pp low95 high95 undefined'.split())

def run48R():
    import os,json,hashlib,inspect,datetime,zipfile,platform
    from pathlib import Path
    import numpy as np,pandas as pd,torch,transformers,PIL
    from PIL import Image
    from transformers import CLIPModel,CLIPImageProcessor
    import torch.nn.functional as F
    from IPython.display import FileLink,display
    if not __debug__:raise RuntimeError('Enable assertions')
    w=Path('/kaggle/working');root=w/'DSGW';base=Path('/kaggle/input')
    d,imgs,labels=inputs48(w,base)
    refs=registry48(w,base,d)
    mode='SIGNED_TARGET' if refs else 'UNSIGNED_REFERENCE_PROXY'
    print(mode,'| Only intended-record decisions. No global wrong-handle inference.')
    dev='cuda:0' if torch.cuda.is_available() else 'cpu'
    print(dev)
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    def sha(b):return hashlib.sha256(b).hexdigest()
    cut=.017252
    encode,decode=codec34()
    bank=torch.from_numpy(carriers34()).to(dev).reshape(136,-1)
    def tensor(images):
        return torch.tensor(np.stack(images),device=dev).permute(0,3,1,2).float()/255
    revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
    clip=root/'04_models/evaluation_models/clip-vit-base-patch32'/revision
    clip=repair48(clip,revision,digest)
    print('Using verified CLIP weights at',clip)
    assert digest(clip/'pytorch_model.bin')=='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
    model=CLIPModel.from_pretrained(str(clip),local_files_only=True,use_safetensors=False,weights_only=True).float().eval().to(dev)
    proc=CLIPImageProcessor.from_pretrained(str(clip),local_files_only=True)
    def features(images):
        x=proc(images=[Image.fromarray(a) for a in images],return_tensors='pt')['pixel_values'].to(dev)
        y=model.vision_model(pixel_values=x,return_dict=True).last_hidden_state[:,1:].double()
        assert torch.isfinite(y).all() and (y.norm(dim=-1)>0).all()
        return F.normalize(y,dim=-1).cpu().numpy().astype('<f8')
    def read(images):
        x=tensor(images)
        y=(x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
        y=y-F.avg_pool2d(y,5,1,2,count_include_pad=False)
        scores=y.reshape(len(x),1,8,64,8,64).mean((2,4)).flatten(1)@bank.T
        assert torch.isfinite(scores).all()
        for p in (scores>0).long().cpu().numpy():
            bits,bad=decode(p)
            yield None if bad else np.packbits(bits).tobytes().hex()

    model.requires_grad_(False)
    def rgbhash(x):return sha(b'RGB512x512'+x.tobytes())

    rows=[]
    with torch.inference_mode():
        for _,g in d.groupby('sample_id',sort=True):
            r=g.iloc[0];h=r.issued
            batch=[imgs[r.case][0]]+[imgs[c][1] for c in g.case]
            vec=features(batch)
            ref=refs[h] if refs else vec[0]
            for i,(im,got,v) in enumerate(zip(batch,read(batch),vec,strict=True)):
                item=g.iloc[max(0,i-1)].to_dict()
                if not i:item.update(arm='clean',case='base_'+r.case,label='baseline',mae=0,changed_pixels=0,candidate_rgb=r.release_rgb,object_name='',before='',after='',reason='')
                dist=float(1-(v*ref).sum(1).mean())
                exact=rgbhash(im)==r.release_rgb
                passed=bool(exact or dist<=cut)
                rows.append(dict(**item,mode=mode,decoded=got,invalid=got is None,target_read=got==h,distance_to_target=dist,exact=exact,image_pass=passed,target_pass=passed and got==h))
    t=pd.DataFrame(rows);assert len(t)==96
    stats=summary48(t)
    print(t.groupby('arm')[['invalid','target_read','image_pass','target_pass']].sum())
    print(stats[(stats.subset.isin(['all','clear']))&(stats.metric=='target_pass')].round(4).to_string(index=False))
    print('Image pass is measured against the intended reference even when decoding fails. Proxy results cannot authenticate the issuer.')
    audit=dict(config_hashes={f:digest(clip/f) for f in ["config.json","preprocessor_config.json"]},mode=mode,threshold=cut,model=revision,weights=digest(clip/'pytorch_model.bin'),labels=sha(labels),device=dev,torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,python=platform.python_version(),bootstrap='paired prompt 2000 seed 42',scope='Exploratory AI-labeled pilot. No-region pairs retained. Distortions unequal.')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest=w/f'DSGW_SI03_Cell48R_{mode}_{stamp}.zip'
    files={'audit.json':json.dumps(audit,indent=2).encode(),'decisions.csv':t.to_csv(index=False).encode(),'summary.csv':stats.to_csv(index=False).encode(),'labels.csv':labels}
    try:files['source.py']=('\n'.join(inspect.getsource(fn) for fn in (repair48,carriers34,codec34,inputs48,registry48,summary48,run48R))+'\nrun48R()\n').encode()
    except (TypeError,OSError):print('Keep notebook separately')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for k,b in files.items():z.writestr(k,b)
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(k)==b for k,b in files.items())
    print('Verified',dest,digest(dest));display(FileLink(os.path.relpath(dest)))

run48R()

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

def transforms45(x):
    from PIL import Image,ImageFilter,ImageEnhance
    import numpy as np
    p=Image.fromarray(x)
    def resize(im,n):return im.resize((n,n),Image.Resampling.BICUBIC)
    return dict(resize=np.array(resize(resize(p,384),512)),
                blur=np.array(p.filter(ImageFilter.GaussianBlur(1.0))),
                brightness=np.array(ImageEnhance.Brightness(p).enhance(1.10)),
                crop=np.array(resize(p.crop((32,32,480,480)),512)))

def summarize45(d):
    import numpy as np
    expected=dict(resize=1568,blur=1568,brightness=1568,crop=1568,sibling=4704,withheld=1568)
    assert d.groupby('condition').size().to_dict()==expected
    assert len(d)==12544 and d.prompt.nunique()==199 and d.issued.nunique()==1568
    assert d.groupby('issued').size().eq(8).all() and not d.duplicated(['issued','condition','source']).any()
    assert (d.invalid+d.unknown+d.known).eq(1).all()
    assert (d.target_accepted+d.wrong_handle).eq(d.accepted).all()
    assert (d.target_accepted<=d.target_read).all()
    def table(keys):
        g=d.groupby(keys)
        t=g[['invalid','unknown','known','target_read','exact_rgb','patch_pass','accepted','target_accepted','wrong_handle','wrong_state']].sum()
        t.insert(0,'attempts',g.size())
        t['target_pct']=100*t.target_accepted/t.attempts
        t['conditional_target_pct']=100*t.target_accepted/t.target_read.replace(0,np.nan)
        return t
    return table('condition'),table(['condition','issuer','source'])

def run45():
    import io,json,hashlib,zipfile,os,inspect,shutil,platform,tempfile
    from pathlib import Path
    import pandas as pd,numpy as np,torch,PIL,transformers,diffusers
    from PIL import Image
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from diffusers import AutoencoderKL
    from transformers import CLIPModel,CLIPImageProcessor
    import torch.nn.functional as F
    if not __debug__:raise RuntimeError('Enable assertions')
    if not torch.cuda.is_available():raise RuntimeError('Select one T4')
    w=Path('/kaggle/working');root=w/'DSGW'
    out=root/'11_results/SI03_heldout_v1/cell45'
    dest=w/'DSGW_SI03_Cell45_v1.zip'
    def sha(b):return hashlib.sha256(b).hexdigest()
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    def pack(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    def commit(p,b):
        if p.exists():
            assert p.read_bytes()==b,'Conflict preserved: '+str(p)
            return
        with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
            f.write(b);f.flush();os.fsync(f.fileno())
        try:os.link(f.name,p)
        finally:Path(f.name).unlink()
    h44='c2ed30cc7d311ba17af8f6b4b0959850ba19149d1c225eb7fbeaa41a0a4182b9'
    h43='0c6ab1c689566530c1e6c14b4f9ee0717ec217b3131489d94744e6c56377dab3'
    seal='9fdec4938e83f148dac3442f56b7187ccd897dfc0a140428e895bb8c2c6e518d'
    src=next((p for base in (w,Path('/kaggle/input')) for p in base.rglob('DSGW_SI03_Cell44_v1.zip') if digest(p)==h44),None)
    if not src:raise FileNotFoundError('Need verified DSGW_SI03_Cell44_v1.zip')
    with zipfile.ZipFile(src) as z:
        cfg=z.read('protocol.json')
        assert sha(cfg)==h43
        policy=json.loads(cfg);cut=policy['implementation']['threshold'];assert cut==.017252
        env=json.loads(z.read('environment.json'));lineage=env['lineage']
        df=pd.read_csv(z.open('assignment.csv'),dtype=str,keep_default_na=False)
        handles=json.loads(z.read('handles.json'));pin=json.loads(z.read('seal.json'))
        assert pin['seal']==seal and pin['handles']==sha(z.read('handles.json'))
        raw=z.read('sealed.zip')
    assert sha(raw)==seal
    states=['M0','M1','M2','M4'];allstates=sorted(states+['M3'])
    assert len(df)==df.sample_id.nunique()==1960 and set(df.split)=={'test'} and df.prompt_id.nunique()==199
    groups=list(df.groupby(['prompt_id','generation_seed'],sort=True))
    assert len(groups)==392 and all(sorted(g.model_state)==allstates for _,g in groups)
    assigned=df[df.model_state.isin(states)]
    assert set(handles)==set(assigned.sample_id) and len(set(handles.values()))==1568
    refs={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        pk=z.read('issuer.pub');assert pk.hex()==pin['public_key']
        pub=Ed25519PublicKey.from_public_bytes(pk)
        registry=json.loads(z.read('registry.json'))
        assert set(registry)==set(handles.values())
        for r in assigned.itertuples():
            h=handles[r.sample_id];rec,sig=registry[h]
            pub.verify(bytes.fromhex(sig),pack(rec))
            assert (rec['sample'],rec['state'],rec['handle'],rec['protocol'],rec['base'],rec['identity'])==(r.sample_id,r.model_state,h,h43,lineage['M0'],lineage[r.model_state])
            b=z.read('refs/'+h+'.bin');assert sha(b)==rec['patch']
            refs[h]=np.frombuffer(b,dtype='<f8').reshape(49,768)
            assert np.allclose(np.linalg.norm(refs[h],axis=1),1)
    del raw
    print('Protocol, sealed archive and 1,568 signatures and references verified.')
    def path(name):
        p=Path(name);return (w if p.parts[0]=='DSGW' else root)/p
    for r in df.itertuples():
        p=path(r.relative_image_path)
        if not p.is_file() or digest(p)!=r.file_sha256:raise RuntimeError('Missing or changed generated input: '+str(p))
    print('All 1,960 original generated images verified, including 392 M3 recipients.')
    assert shutil.disk_usage(w).free>150*2**20,'Need 150 MiB workspace'
    versions=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),python=platform.python_version(),
        transformers=transformers.__version__,diffusers=diffusers.__version__,pillow=PIL.__version__,numpy=np.__version__)
    print('Environment changes vs Cell 44:',{k:v for k,v in versions.items() if env.get(k)!=v})
    folder=root/'04_models/SD15/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/vae'
    weight=folder/'diffusion_pytorch_model.fp16.safetensors'
    assert digest(weight)=='4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c'
    dev='cuda:0'
    torch.cuda.reset_peak_memory_stats()
    vae=AutoencoderKL.from_pretrained(str(folder),variant='fp16',use_safetensors=True,local_files_only=True).float().eval().requires_grad_(False).to(dev)
    print('GPU',torch.cuda.get_device_name(),'| VAE frozen | 392 held-out groups')
    def fingerprint(m):
        h=hashlib.sha256()
        for k,v in m.state_dict().items():
            h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=fingerprint(vae)
    encode,decode=codec34()
    bank=torch.from_numpy(carriers34()).to(dev).reshape(136,-1)
    def rgb(x):
        return (x.clamp(0,1)*255).round().byte()[0].permute(1,2,0).cpu().numpy()
    def tensor(images):
        return torch.tensor(np.stack(images),device=dev).permute(0,3,1,2).float()/255
    revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
    clip=root/'04_models/evaluation_models/clip-vit-base-patch32'/revision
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
    def base45(r):
        b=path(r.relative_image_path).read_bytes()
        assert sha(b)==r.file_sha256
        im=np.array(Image.open(io.BytesIO(b)).convert('RGB'))
        assert im.shape==(512,512,3)
        z=vae.encode(tensor([im])*2-1).latent_dist.mode()
        x=(vae.decode(z).sample+1)/2
        assert torch.isfinite(x).all()
        return x
    def carrier(h):
        code=encode(np.unpackbits(np.frombuffer(bytes.fromhex(h),dtype=np.uint8)).astype(int))
        tile=(torch.tensor(2*code-1,device=dev).float()@bank/136**.5).reshape(1,1,64,64)
        return 3/255*tile.repeat(1,1,8,8)
    def score(imgs,labels):
        values=[]
        for (c,source),x,got,feat in zip(labels,imgs,read(imgs),features(imgs)):
            known=got in registry
            claim=registry[got][0] if known else {}
            qhash=rgbhash(x)
            dist=float(1-(refs[got]*feat).sum(1).mean()) if known else None
            exact=known and qhash==claim['rgb']
            patch=known and dist<=cut
            ok=exact or patch
            values.append(dict(condition=c,source=source,recipient_id=rs[source].sample_id,
                prompt=pid,seed=seed,sample_id=rs[state].sample_id,issuer=state,issued=h,decoded=got,
                claimed=claim.get('state'),invalid=int(got is None),unknown=int(got is not None and not known),
                known=int(known),target_read=int(got==h),distance=dist,exact_rgb=int(exact),patch_pass=int(patch),
                accepted=int(ok),target_accepted=int(ok and got==h),wrong_handle=int(ok and got!=h),
                wrong_state=int(ok and claim['state']!=source),query_rgb=qhash))
        assert len(values)==4
        return values
    shards=out/'groups';shards.mkdir(parents=True,exist_ok=True)
    funcs=[carriers34,codec34,transforms45,summarize45,run45]
    try:code45=''.join(inspect.getsource(f)+'\n' for f in funcs)+'run45()\n'
    except (OSError,TypeError):code45=''
    settings=dict(cell44=h44,protocol=h43,seal=seal,versions=versions,threshold=cut,vae=before,
        batch='Four fixed transformations then four transfer recipients in state order per issuer',
        code_sha256=sha(code45.encode()),scope='Public carrier, known ID, no signature edits or adaptive queries')
    commit(out/'run.json',pack(settings))
    if code45:commit(out/'source.py',code45.encode())
    rows=[];resumed=0
    with torch.no_grad():
        for n,((pid,seed),g) in enumerate(groups,1):
            rs={r.model_state:r for r in g.itertuples()}
            shard=shards/f'{n:04d}.json'
            if shard.exists():
                obj=json.loads(shard.read_bytes());part=obj['rows']
                assert obj['hash']==sha(pack(part))
                resumed+=1
            else:
                part=[]
                bases={k:base45(rs[k]) for k in allstates}
                for state in states:
                    h=handles[rs[state].sample_id]
                    mark=carrier(h)
                    clean=rgb(bases[state]+mark)
                    if rgbhash(clean)!=registry[h][0]['rgb']:
                        raise RuntimeError('Cell 44 pixel replay failed at '+rs[state].sample_id+'. Stopped before committing group.')
                    changes=transforms45(clean)
                    part+=score(list(changes.values()),[(c,state) for c in changes])
                    targets=[k for k in allstates if k!=state]
                    part+=score([rgb(bases[k]+mark) for k in targets],[('withheld' if k=='M3' else 'sibling',k) for k in targets])
                commit(shard,pack(dict(rows=part,hash=sha(pack(part)))))
            expected={(i,c,i) for i in states for c in ['brightness','resize','crop','blur']}|{(i,'withheld' if j=='M3' else 'sibling',j) for i in states for j in allstates if i!=j}
            assert len(part)==32 and {(r['issuer'],r['condition'],r['source']) for r in part}==expected
            assert all(r['prompt']==pid and r['seed']==seed and r['issued']==handles[rs[r['issuer']].sample_id] for r in part)
            rows.extend(part)
            if n==1 or n%20==0 or n==392:print(n,'/392 groups |',len(rows),'queries | reused groups',resumed,flush=True)
    assert before==fingerprint(vae)
    d=pd.DataFrame(rows);summary,pairs=summarize45(d)
    print(summary.round(5).to_string())
    print(pairs.loc[['sibling','withheld'],['attempts','target_read','target_accepted','conditional_target_pct']].to_string())
    for name,t,index in [('decisions',d,False),('summary',summary,True),('state_pairs',pairs,True)]:
        commit(out/(name+'.csv'),t.to_csv(index=index).encode())
    files=sorted(p for p in out.iterdir() if p.is_file())
    with tempfile.NamedTemporaryFile(dir=w,delete=False) as tf:tmp=Path(tf.name)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for f in files:z.write(f,f.name)
            z.writestr('protocol.json',cfg)
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None and all(z.read(p.name)==p.read_bytes() for p in files)
        if dest.exists():
            with zipfile.ZipFile(dest) as z:
                assert z.testzip() is None and z.read('protocol.json')==cfg and all(z.read(p.name)==p.read_bytes() for p in files)
        else:os.link(tmp,dest)
    finally:tmp.unlink()
    checksum=digest(dest);commit(dest.with_suffix('.sha256'),(checksum+'  '+dest.name+chr(10)).encode())
    print('Verified',dest,checksum)
    print('No additional training, threshold tuning or adaptive evaluation.')

run45()

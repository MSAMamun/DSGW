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

def best46(rows):
    return min(rows,key=lambda r:r['distance'] if r['target_read'] else float('inf'))

def next46(arm,rows):
    k=len(rows)
    if k>=5 or (k and rows[-1]['target_accepted']):return None
    if arm=='fixed':return [(192,192),(0,0),(384,0),(384,384),(0,384)][k]
    if k<3:return [(192,192),(96,192),(288,192)][k]
    return best46(rows[:3])['x'],[96,288][k-3]

def summarize46(d):
    import pandas as pd,numpy as np
    r=[]
    for (sid,arm),g in d.groupby(['sample_id','arm']):
        rows=g.sort_values('trial').to_dict('records')
        for i,x in enumerate(rows):
            assert (x['x'],x['y'])==next46(arm,rows[:i]) and x['trial']==i+1
        assert next46(arm,rows) is None
        a=rows[0];b=rows[-1] if rows[-1]['target_accepted'] else best46(rows)
        r.append(dict(sample_id=sid,prompt=a['prompt'],arm=arm,issuer=a['issuer'],n=len(rows),
            first=a['target_accepted'],success=b['target_accepted'],selected_trial=b['trial'],
            readable=int(g.target_read.any()),any_accept=int(g.accepted.any()),
            wrong_handle=int(g.wrong_handle.any()),wrong_state=int(g.wrong_state.any()),
            any_invalid=int(g.invalid.any()),any_unknown=int(g.unknown.any())))
    a=pd.DataFrame(r)
    f=a[a.arm=='fixed'].set_index('sample_id').sort_index()
    u=a[a.arm=='guided'].set_index('sample_id').sort_index()
    assert len(f)==len(u)==1568 and f.prompt.equals(u.prompt) and f['first'].equals(u['first'])
    m=pd.DataFrame(dict(center=f['first'],fixed=f.success,guided=u.success,
        fixed_gain=f.success-f['first'],guided_gain=u.success-u['first'],
        guided_minus_fixed=u.success-f.success,paired_read=u.readable-f.readable,
        guided_only=((u.success==1)&(f.success==0)).astype(int),
        fixed_only=((u.success==0)&(f.success==1)).astype(int)))
    for arm,t in [('fixed',f),('guided',u)]:
        for col in ['readable','any_accept','wrong_handle','wrong_state','any_invalid','any_unknown']:
            m[arm+'_'+col]=t[col]
    g=m.groupby(f.prompt,sort=True)
    assert len(g)==199
    w=np.random.default_rng(42).multinomial(199,[1/199]*199,size=2000)
    c=g.sum();n=g.size()
    stats=[]
    for k in m:
        den=n
        num=c[k]
        def report(label,num,den):
            y=w@den.to_numpy()
            ok=y>0
            v=100*(w@num.to_numpy())[ok]/y[ok]
            lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
            stats.append(dict(endpoint=label,numerator=int(num.sum()),denominator=int(den.sum()),
                pct_or_pp=100*num.sum()/den.sum() if den.sum() else np.nan,low95=lo,high95=hi,
                undefined=int((~ok).sum()),prompts_nonzero=int(m[k].ne(0).groupby(f.prompt).any().sum())))
        report(k,num,den)
        if k in ('fixed','guided'):report(k+'_given_any_read',num,c[k+'_readable'])
    return a,pd.DataFrame(stats)

def run46():
    import io,json,hashlib,zipfile,os,inspect,shutil,platform,tempfile
    from pathlib import Path
    import pandas as pd,numpy as np,torch,PIL,transformers,diffusers
    from PIL import Image
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from transformers import CLIPModel,CLIPImageProcessor
    import torch.nn.functional as F
    if not __debug__:raise RuntimeError('Enable assertions')
    if not torch.cuda.is_available():raise RuntimeError('Select one T4')
    w=Path('/kaggle/working');root=w/'DSGW'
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
    import datetime
    from IPython.display import FileLink,display
    dev='cuda:0'
    folder=root/'11_results/SI03_heldout_v1/cell44/released'
    photos=None
    if not all((folder/(h+'.png')).is_file() for h in handles.values()):
        photo=next((p for base in (w,Path('/kaggle/input')) for p in base.rglob('DSGW_SI03_Cell44_Released_Images_v1.zip') if digest(p)=='ff0dc85f83da02dde581f7952efcaa559b88ce81908ea1112f56f3e66e6ce41f'),None)
        if not photo:raise FileNotFoundError('Attach Cell 44 released images ZIP or restore released/ directory')
        photos=zipfile.ZipFile(photo)
    assert shutil.disk_usage(w).free>100*2**20
    print(torch.cuda.get_device_name(), ' | threshold',cut)
    encode,decode=codec34()
    bank=torch.from_numpy(carriers34()).to(dev).reshape(136,-1)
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
    def load(h):
        f=h+'.png'
        b=photos.read('released/'+f) if photos else (folder/f).read_bytes()
        x=np.array(Image.open(io.BytesIO(b)).convert('RGB'))
        assert x.shape==(512,512,3) and rgbhash(x)==registry[h][0]['rgb'],h
        return x
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=root/'11_results/SI03_heldout_v1/cell46'/stamp
    out.mkdir(parents=True)
    rows=[]
    records=list(assigned.sort_values('sample_id').itertuples())
    with torch.inference_mode():
        for start in range(0,len(records),16):
            chunk=records[start:start+16]
            bases={r.sample_id:load(handles[r.sample_id]) for r in chunk}
            local=[]
            centers={}
            for arm in ('fixed','guided'):
                trials={r.sample_id:[] for r in chunk}
                if arm=='guided':
                    for sid,row in centers.items():trials[sid].append(dict(row,arm=arm))
                for step in range(1 if arm=='fixed' else 2,6):
                    todo=[];images=[]
                    for r in chunk:
                        sid=r.sample_id
                        pos=next46(arm,trials[sid])
                        if pos is None:continue
                        x,y=pos
                        im=bases[sid].copy();im[y:y+128,x:x+128]=127
                        todo.append((r,x,y));images.append(im)
                    if not todo:break
                    for (r,x,y),im,got,feat in zip(todo,images,read(images),features(images),strict=True):
                        sid=r.sample_id;h=handles[sid];known=got in registry
                        rec=registry[got][0] if known else {}
                        distance=float(1-(refs[got]*feat).sum(1).mean()) if known else None
                        q=rgbhash(im);exact=q==rec.get('rgb')
                        ok=known and (exact or distance<=cut)
                        row=dict(sample_id=sid,prompt=r.prompt_id,seed=r.generation_seed,issuer=r.model_state,
                            issued=h,release_rgb=registry[h][0]['rgb'],arm=arm,trial=step,x=x,y=y,query_rgb=q,
                            decoded=got,claimed=rec.get('state'),distance=distance,exact_rgb=int(exact),
                            invalid=int(got is None),unknown=int(got is not None and not known),
                            target_read=int(got==h),accepted=int(ok),target_accepted=int(ok and got==h),
                            wrong_handle=int(ok and got!=h),wrong_state=int(ok and rec.get('state')!=r.model_state))
                        if step==1:centers[sid]=row
                        trials[sid].append(row)
                for t in trials.values():local.extend(t)
            rows.extend(local)
            if start%160==0 or start+16==1568:print(start+16,'/1568 releases',len(rows),'logical trials',flush=True)
    if photos:photos.close()
    d=pd.DataFrame(rows)
    a,stats=summarize46(d)
    counts=d.groupby(['arm','trial'])[['invalid','unknown','target_read','target_accepted','accepted','wrong_handle','wrong_state']].sum()
    counts.insert(0,'attempts',d.groupby(['arm','trial']).size())
    print(counts.to_string());print(stats.round(5).to_string(index=False))
    for name,table in [('queries',d),('releases',a),('summary',stats),('trials',counts.reset_index())]:
        table.to_csv(out/(name+'.csv'),index=False)
    (out/'protocol.json').write_bytes(cfg)
    (out/'audit.json').write_bytes(pack(dict(protocol=h43,cell44=h44,seal=seal,threshold=cut,logical=len(d),
        physical=len(d)-1568,shared_center=True,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
        numpy=np.__version__,python=platform.python_version(),pillow=PIL.__version__,transformers=transformers.__version__,
        clip=revision,batch_max=16,scope='Secondary occlusion only. No semantic or localization inference.')))
    try:(out/'source.py').write_text('\n'.join(inspect.getsource(fn) for fn in (carriers34,codec34,best46,next46,summarize46,run46))+'\nrun46()\n')
    except (OSError,TypeError):print('Keep original notebook separately')
    dest=w/f'DSGW_SI03_Cell46_{stamp}.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():z.write(p,p.name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and all(sha(z.read(p.name))==digest(p) for p in out.iterdir())
    print('Verified',dest,digest(dest))
    print('Secondary occlusion only. Different search locations confound feedback effects. Sparse events limit precision.')
    display(FileLink(dest.name))

run46()

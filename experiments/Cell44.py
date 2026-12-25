def plan43(pins, manifests):
    states=['M0','M1','M2','M4']
    return dict(version='DSGW-SI03-1.0',inputs=pins,manifest_records=manifests,
      scope='Prospective for DSGW only. Images were previously used for passive attribution. One trajectory. No live model attestation.',
      population=dict(split='test',selection='All Cell 24 complete matched prompt and generation_seed groups. Both available seeds. Require all five states once per group.',
        groups=392,prompts=199,registered=states,withheld='M3',issuances=1568,
        exclusion='No post hoc exclusions. Stop on mismatches. Retain unreadable, invalid and failed queries in unconditional denominators.',
        isolation='Check prompt and seed disjointness against train and validation before issuance. M3 receives no record.'),
      implementation=dict(reference='Cell 36 implementation, FP32 VAE mode reconstruction from pinned FP16 weights, 512x512 RGB',
        vae_sha256='4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c',
        clip_sha256='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f',
        carrier='Cell 36 carriers34 and codec34 unchanged. 136 orthonormal 64x64 cosine carriers, seed 42, tiled 8x8. Eight shortened (17,12) Hamming blocks.',
        payload='Unique random 96-bit handle per issuance. Persist assignment before scoring. No retries on decoding failure.',
        strength=3,embedding='Add signed carrier sum times 3/(255 sqrt(136)) to all channels before clipping and rounding. Use Cell 36 reader.',
        registry='Ed25519 over canonical Cell 36 record including handle, sample, base and checkpoint identities, released RGB digest, marked reference feature digest and protocol digest. Pin public key. Complete registry before scoring. Verify signature and digests before acceptance.',
        reference_features='Marked release, CLIP ViT-B/32, Cell 36 preprocessing, final 49 non-CLS tokens individually L2 normalized in float64. Mean corresponding cosine distance.',
        threshold=0.017252,decision='Require valid lookup and either exact issued RGB match or distance <= threshold. Report patch-only decisions separately. Unknown or invalid fails closed.',
        baselines=['valid lookup only','valid lookup and exact RGB','valid lookup and patch distance','full DSGW'],
        calibration='No threshold fitting or replacement. Cell 42 fold thresholds excluded.'),
      queries=dict(clean='Released image',jpeg90='Pillow JPEG quality 90 subsampling 2',jpeg70='Pillow JPEG quality 70 subsampling 2',
        unmarked='Unmarked VAE reconstruction of each issuer image',
        resize='Pillow bicubic 512 to 384 to 512',blur='Pillow GaussianBlur radius 1.0',
        brightness='Pillow brightness factor 1.10',crop='Central 448 square resized to 512 with Pillow bicubic, report separately as geometric stress',
        adaptive='Secondary score-guided occlusion on each release. Same 128 square and gray fill as fixed control. Start at (192,192). Probe (96,192) then (288,192). Select the lowest intended-record distance among probes including center, treating unreadable as infinity, ties by trial order. At selected x probe y=96 then y=288. Stop on first intended acceptance. Log coordinates, decoded handle and scores. Compare any intended acceptance at budget five against fixed control, paired by release. This limited feedback experiment does not establish semantic editing resistance.',
        sibling='Each issued handle on each of three other registered reconstructions in same matched group, same strength and codec as issuance. 4704 directed attempts.',
        withheld='Each issued handle on matched M3 reconstruction, 1568 attempts, report separately.',
        occlusion='Secondary targeted edit stress on each marked release. Overwrite a 128x128 square with solid RGB (127,127,127). First use top-left coordinate (192,192), then four corners clockwise from top left with offsets 0 or 384. Stop at first target acceptance, otherwise choose trial with smallest decoded-target distance and center if none readable. Verifier feedback controls stopping. Report first versus any success per release, budget 5, log all attempted coordinates and outcomes. This fixed sequence measures occlusion acceptance only. No semantic-change or localization claim.'),
      endpoints=dict(primary=['JPEG90 intended acceptance / 1568','JPEG70 intended acceptance / 1568','Sibling intended acceptance / sibling attempts retrieving intended record'],
        secondary=['Sibling intended acceptance / 4704','M3 intended acceptance unconditional and conditional','Any valid acceptance, wrong handle, wrong checkpoint, invalid and unknown by condition','Clean exact identifier recovery and unmarked any acceptance','Embedding PSNR and SSIM against unmarked reconstruction, separate from original-to-release distortion'],
        definitions='Target success requires intended handle and acceptance. Conditional denominator requires valid intended lookup before content checks. Report numerators and denominators. Empty denominator undefined. PSNR RGB range 255, SSIM channel_axis=-1, win_size=7, data_range=255. Report infinite PSNR separately.',
        statistics='Image-weighted ratios. Resample 199 prompt clusters with replacement 2000 times using numpy default_rng(42), sorted prompt IDs, preserving all seeds, states and directions together. Paired baseline differences in percentage points. Percentile 95% intervals. Report undefined draws, affected prompts and sparse-event limitations. Zero observed errors do not establish zero risk.',
        integrity='Record versions, input hashes, per-query decisions, prompt and seed, signed registry and references. No private keys in outputs. Document deviations separately before analysis.'))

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

def run44():
    import hashlib, json, io, inspect, zipfile, copy
    from pathlib import Path
    from datetime import datetime,timezone
    import torch, numpy as np, pandas as pd
    from torch import nn
    import torch.nn.functional as F
    from diffusers import AutoencoderKL
    from PIL import Image
    from skimage.metrics import structural_similarity
    if not torch.cuda.is_available(): raise RuntimeError('Enable one GPU for Cell 44.')
    root=Path('/kaggle/working/DSGW')
    def digest(p):
        with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
    def path(s):
        p=Path(s)
        return (root.parent if p.parts[0]=='DSGW' else root)/p

    import shutil,tempfile,os,platform,PIL,transformers,diffusers
    if not __debug__:raise RuntimeError('Enable Python assertions.')
    w=root.parent
    def sha(b):return hashlib.sha256(b).hexdigest()
    pin=dict(cell42='ce436859695d9b49716fc72fee1b7924c1b51ee6ea9644d22b100707bca94e4f',
        cell41='6760f2507ca50e977914b8bb6c658eb8c6c96382bd3018d17b941f98f080dd63',
        cell24='b6228673567b3ef1fa90c55a06a4e6bf4f3a3b5e336f8279a633872abd41b2a8',
        cell37='16cb86090d3e4b9fdcabdfe171be17f9498f57880b7f20af2be298db78f0edf9',
        cell36='576e653f52b377da1ecd96bb6759f65776e62cda13483ed0c975a4f87aad6661')
    def find(pattern,h=None):
        for folder in (w,Path('/kaggle/input')):
            for f in folder.rglob(pattern):
                if f.is_file() and (not h or digest(f)==h):return f
        raise FileNotFoundError('Required archive '+pattern+' missing or checksum mismatch')
    frozen=find('DSGW_SI03_Cell43_v1.zip')
    with zipfile.ZipFile(frozen) as z:
        audit=z.read('cell24.json'); policy=z.read('protocol.json')
        assert sha(audit)==pin['cell24'] and z.read('protocol.sha256').decode().split()[0]==sha(policy)
    art=json.loads(audit)['artifacts']
    manifests={k:v for k,v in art.items() if 'manifest' in k.lower() and 'matched' in k.lower()}
    assert json.loads(policy)==plan43(pin,manifests),'Protocol differs from Cell 43'
    print('Cell 43 verified',sha(policy),flush=True)
    with zipfile.ZipFile(find('*Cell37*.zip',pin['cell37'])) as z:
        pilot=z.read('DSGW_SI03_Cell36_20261223T151053241817Z.zip')
    assert sha(pilot)==pin['cell36']
    with zipfile.ZipFile(io.BytesIO(pilot)) as z:prior=json.loads(z.read('protocol.json'))
    def manifest(e):
        f=path(next(e[k] for k in ('path','relative_path','file','csv_path') if k in e))
        assert digest(f)==next(e[k] for k in ('sha256','file_sha256','csv_sha256') if k in e),f
        return pd.read_csv(f,dtype=str,keep_default_na=False)
    print('Manifest keys',list(manifests))
    train=manifest(manifests['manifest_complete_matched_train'])
    val=manifest(manifests['manifest_complete_matched_validation'])
    tests={k:manifest(e) for k,e in manifests.items() if 'test' in k.lower()}
    print('Test row counts',{k:len(v) for k,v in tests.items()})
    full=[v for v in tests.values() if len(v)==1960]
    df=(full[0] if full else pd.concat(list(tests.values()),ignore_index=True)).copy()
    assert len(df)==df.sample_id.nunique()==df.file_sha256.nunique()==1960
    assert set(df.split)=={'test'} and df.prompt_id.nunique()==199
    states=['M0','M1','M2','M4']
    df.generation_seed=df.generation_seed.astype('int64')
    for devset in [train,val]:
        assert set(df.prompt_id).isdisjoint(devset.prompt_id)
        assert set(df.generation_seed).isdisjoint(devset.generation_seed.astype('int64'))
    cols=['prompt_id','generation_seed']
    groups=df.groupby(cols)
    assert len(groups)==df.generation_seed.nunique()==392 and all(set(g.model_state)==set(states+['M3']) for _,g in groups)
    df=df.sort_values(cols+['model_state']).reset_index(drop=True)
    issued=df[df.model_state.isin(states)]
    assert len(issued)==1568
    print('199 prompts, 392 complete groups. M3 metadata only. GPU',torch.cuda.get_device_name())
    out=root/'11_results/SI03_heldout_v1/cell44'
    if (out/'complete.json').exists():
        done=json.loads((out/'complete.json').read_text())
        assert digest(w/done['file'])==done['sha256']
        print('Already complete',done);return
    if shutil.disk_usage(w).free < 2.2*2**30:raise RuntimeError('Need 2.2 GiB headroom for references, images and archive')
    for r in issued.itertuples():
        assert digest(path(r.relative_image_path))==r.file_sha256,r.sample_id
    folder=root/'04_models/SD15/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/vae'
    weight=folder/'diffusion_pytorch_model.fp16.safetensors'
    assert digest(weight)=='4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c'
    dev='cuda:0'
    torch.cuda.reset_peak_memory_stats()
    vae=AutoencoderKL.from_pretrained(str(folder),variant='fp16',use_safetensors=True,local_files_only=True).float().eval().requires_grad_(False).to(dev)
    print('GPU',torch.cuda.get_device_name(),'| VAE frozen | 64 training images')
    def fingerprint(m):
        h=hashlib.sha256()
        for k,v in m.state_dict().items():
            h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=fingerprint(vae)
    encode,decode=codec34()
    bank=torch.from_numpy(carriers34()).to(dev).reshape(136,-1)
    rows=[]
    def jpeg(a,q):
        buf=io.BytesIO()
        Image.fromarray(a).save(buf,'JPEG',quality=q,subsampling=2)
        buf.seek(0)
        return np.array(Image.open(buf).convert('RGB'))
    def rgb(x):
        return (x.clamp(0,1)*255).round().byte()[0].permute(1,2,0).cpu().numpy()
    def tensor(images):
        return torch.tensor(np.stack(images),device=dev).permute(0,3,1,2).float()/255
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.exceptions import InvalidSignature
    from transformers import CLIPModel, CLIPImageProcessor
    import secrets
    revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
    clip=root/'04_models/evaluation_models/clip-vit-base-patch32'/revision
    assert digest(clip/'pytorch_model.bin')=='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
    model=CLIPModel.from_pretrained(str(clip),local_files_only=True,use_safetensors=False,weights_only=True).float().eval().to(dev)
    proc=CLIPImageProcessor.from_pretrained(str(clip),local_files_only=True)
    lineage={'M0':digest(root/'04_models/M0_artifact_identity_v1.json')}
    assert lineage['M0']=='ea1525aed3611113f9ab934f393354cebef6a50625e7e70c426688e6eb6fdded'
    for state in ['M1','M2','M4']:
        lineage[state]=digest(root/'04_models/SI02_LoRA_trajectory_v1_0_0/scientific_checkpoints'/state/'adapter_model.safetensors')
    def pack(obj):return json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
    def sha(b):return hashlib.sha256(b).hexdigest()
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

    assert lineage==prior['states'] and before==prior['vae'] and revision==prior['clip']
    model.requires_grad_(False)
    out.mkdir(parents=True,exist_ok=True)
    photos=out/'released';photos.mkdir(exist_ok=True)
    def commit(f,b):
        with tempfile.NamedTemporaryFile(dir=f.parent,delete=False) as t:
            t.write(b);t.flush();os.fsync(t.fileno())
        try:
            try:os.link(t.name,f)
            except FileExistsError:pass
            assert f.read_bytes()==b,'Existing output conflict '+str(f)
        finally:Path(t.name).unlink()
    commit(out/'protocol.json',policy)
    commit(out/'assignment.csv',df.to_csv(index=False).encode())
    env=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),python=platform.python_version(),
        transformers=transformers.__version__,diffusers=diffusers.__version__,pillow=PIL.__version__,numpy=np.__version__,lineage=lineage)
    commit(out/'environment.json',pack(env))
    hf=out/'handles.json'
    if not hf.exists():commit(hf,pack({sid:secrets.token_hex(12) for sid in issued.sample_id}))
    handles=json.loads(hf.read_bytes())
    assert set(handles)==set(issued.sample_id) and len(set(handles.values()))==1568
    assert all(len(bytes.fromhex(h))==12 and h==bytes.fromhex(h).hex() for h in handles.values())
    def render(r):
        b=path(r.relative_image_path).read_bytes()
        assert sha(b)==r.file_sha256
        im=np.array(Image.open(io.BytesIO(b)).convert('RGB'))
        assert im.shape==(512,512,3)
        z=vae.encode(tensor([im])*2-1).latent_dist.mode()
        base=(vae.decode(z).sample+1)/2
        assert torch.isfinite(base).all()
        h=handles[r.sample_id]
        code=encode(np.unpackbits(np.frombuffer(bytes.fromhex(h),dtype=np.uint8)).astype(int))
        tile=(torch.tensor(2*code-1,device=dev).float()@bank/136**.5).reshape(1,1,64,64)
        return im,rgb(base),rgb(base+3/255*tile.repeat(1,1,8,8))
    def rgbhash(a):return sha(b'RGB512x512'+a.tobytes())
    def fidelity(x,y):
        mse=np.mean((x.astype(float)-y)**2)
        return [float(10*np.log10(255**2/mse)) if mse else 'inf',float(structural_similarity(x,y,channel_axis=-1,data_range=255))]
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    seal=out/'sealed.zip'
    cutoff=.017252
    with torch.no_grad():
        if not seal.exists():
            key=Ed25519PrivateKey.generate()
            registry={}; quality=[]
            temp=out/'sealed.partial'
            with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
                for n,r in enumerate(issued.itertuples(),1):
                    h=handles[r.sample_id]
                    orig,u,x=render(r)
                    buf=io.BytesIO();Image.fromarray(x).save(buf,'PNG')
                    commit(photos/(h+'.png'),buf.getvalue())
                    ref=features([x])[0]
                    assert ref.shape==(49,768)
                    rec=dict(handle=h,state=r.model_state,identity=lineage[r.model_state],base=lineage['M0'],sample=r.sample_id,
                             patch=sha(ref.tobytes()),rgb=rgbhash(x),protocol=sha(policy))
                    registry[h]=[rec,key.sign(pack(rec)).hex()]
                    z.writestr('refs/'+h+'.bin',ref.tobytes())
                    quality.append([r.sample_id,*fidelity(u,x),*fidelity(orig,x)])
                    if n%100==0 or n==1568:print('Issued',n,flush=True)
                z.writestr('issuer.pub',key.public_key().public_bytes_raw())
                z.writestr('registry.json',pack(registry))
                z.writestr('quality.csv',pd.DataFrame(quality,columns=['sample_id','embedding_psnr','embedding_ssim','total_psnr','total_ssim']).to_csv(index=False))
            del key
            os.replace(temp,seal)
        with zipfile.ZipFile(seal) as z:
            registry=json.loads(z.read('registry.json'))
            pub=Ed25519PublicKey.from_public_bytes(z.read('issuer.pub'))
            assert set(registry)==set(handles.values())
            refs={}
            for r in issued.itertuples():
                h=handles[r.sample_id];rec,sig=registry[h]
                pub.verify(bytes.fromhex(sig),pack(rec))
                assert (rec['handle'],rec['sample'],rec['state'],rec['identity'],rec['base'],rec['protocol'])==(h,r.sample_id,r.model_state,lineage[r.model_state],lineage['M0'],sha(policy))
                raw=z.read('refs/'+h+'.bin')
                assert sha(raw)==rec['patch']
                refs[h]=np.frombuffer(raw,dtype='<f8').reshape(49,768)
                assert np.allclose(np.linalg.norm(refs[h],axis=1),1)
            commit(out/'quality.csv',z.read('quality.csv'))
        commit(out/'seal.json',pack(dict(seal=digest(seal),public_key=pub.public_bytes_raw().hex(),handles=digest(hf))))
        print('Registry verified before scoring',digest(seal),flush=True)
        for n,r in enumerate(issued.itertuples(),1):
            h=handles[r.sample_id]
            _,u,x=render(r)
            assert rgbhash(x)==registry[h][0]['rgb']
            with Image.open(photos/(h+'.png')) as saved:assert np.array_equal(x,np.asarray(saved))
            imgs=[x,jpeg(x,90),jpeg(x,70),u]
            for c,q,got,f in zip(['clean','jpeg90','jpeg70','unmarked'],imgs,read(imgs),features(imgs)):
                known=got in registry
                rec=registry[got][0] if known else {}
                dist=float(1-(refs[got]*f).sum(1).mean()) if known else None
                exact=known and rgbhash(q)==rec['rgb']
                patch=known and dist<=cutoff
                ok=exact or patch
                rows.append(dict(sample_id=r.sample_id,prompt=r.prompt_id,seed=r.generation_seed,issuer=r.model_state,condition=c,
                    issued=h,decoded=got,invalid=int(got is None),unknown=int(got is not None and not known),known=int(known),target_read=int(got==h),
                    exact_rgb=int(exact),distance=dist,patch_pass=int(patch),accepted=int(ok),target_accepted=int(ok and got==h),
                    wrong_handle=int(ok and got!=h),wrong_state=int(ok and rec['state']!=r.model_state),query_rgb=rgbhash(q)))
            if n%100==0 or n==1568:print('Verified releases',n,flush=True)
    assert fingerprint(vae)==before
    d=pd.DataFrame(rows)
    assert len(d)==6272 and not d.duplicated(['sample_id','condition']).any()
    report=d.groupby('condition')[['invalid','unknown','known','target_read','exact_rgb','patch_pass','accepted','target_accepted','wrong_handle','wrong_state']].sum()
    print(report.to_string())
    commit(out/'decisions.csv',d.to_csv(index=False).encode())
    commit(out/'summary.csv',report.to_csv().encode())
    print(pd.read_csv(out/'quality.csv').describe().to_string())
    try:commit(out/'source.py',(''.join(inspect.getsource(f)+'\n' for f in [plan43,carriers34,codec34,run44])+'run44()\n').encode())
    except (OSError,TypeError):print('Keep notebook separately')
    dest=w/'DSGW_SI03_Cell44_v1.zip'
    files=sorted(f for f in out.iterdir() if f.is_file() and f.suffix in ['.json','.zip','.csv','.py'])
    with zipfile.ZipFile(dest.with_suffix('.partial'),'w') as z:
        for f in files:z.write(f,f.name)
    with zipfile.ZipFile(dest.with_suffix('.partial')) as z:
        for f in files:
            with z.open(f.name) as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest(f)
    os.replace(dest.with_suffix('.partial'),dest)
    result=dict(file=dest.name,sha256=digest(dest),protocol=sha(policy),seal=digest(seal),images='Separate released/ PNG directory, excluded from compact backup')
    commit(out/'complete.json',pack(result))
    print(dest,result,photos)
    print('No M3 pixels or transfer queries used. Keep archive and released PNGs. No private key saved.')

run44()

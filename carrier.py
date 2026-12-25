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

import numpy as np
from scipy.ndimage import uniform_filter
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

if __name__ == '__main__':
    bits=np.random.default_rng(42).integers(2,size=96)
    image=np.full((512,512,3),128,dtype=np.uint8)
    recovered,bad=read(embed(image,bits,None),None)
    assert not bad and np.array_equal(bits,recovered)
    print('Synthetic carrier round trip passed')

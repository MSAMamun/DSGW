"""Reassemble and verify the original supplementary PDF without external packages."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
raw = b''.join((root/'docs'/'original'/f'part-{i:02}').read_bytes() for i in range(8))
if hashlib.sha256(raw).hexdigest() != '6b3b159a381977ac7bbbd038efceaae9bbdab8b5fb2e5412ba407ebac1a47ccf':
    raise ValueError('Original PDF verification failed')
out = root/'DSGW_v49_Supplementary_Material.pdf'
if out.exists() and out.read_bytes()!=raw:
    raise FileExistsError(out)
out.write_bytes(raw)
print('Verified',out)

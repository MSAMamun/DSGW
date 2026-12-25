"""Reassemble and verify the original supplementary PDF without external packages."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
raw = b''.join((root/'docs'/'original'/f'part-{i:02}').read_bytes() for i in range(8))
if hashlib.sha256(raw).hexdigest() != '9b220c4539a2ebac95cebdb4d7e672bcfe618d857dd7828ff4d680b5fe58ed2b':
    raise ValueError('Original PDF verification failed')
out = root/'DSGW_v42_Supplementary_Material.pdf'
if out.exists() and out.read_bytes()!=raw:
    raise FileExistsError(out)
out.write_bytes(raw)
print('Verified',out)

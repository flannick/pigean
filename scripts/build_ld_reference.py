"""Pack a SNP-major PLINK trio from a MAGMA ZIP into one indexed HuGE file.

Maintainer tool. No PLINK installation or unpacked copy is required.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

BLOCK_BP = 250_000


def build(source, output, *, population, build_name):
    if output.exists():
        raise FileExistsError(output)
    h = hashlib.sha256()
    with source.open('rb') as handle:
        for buf in iter(lambda: handle.read(1 << 20), b''):
            h.update(buf)
    with zipfile.ZipFile(source) as z, tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        try:
            prefix, = [s[:-4] for s in z.namelist() if s.endswith('.bed')]
            n = len(z.read(prefix+'.fam').splitlines())
            stride = (n + 3) // 4
            if n < 2:
                raise ValueError('Reference must contain genotypes for multiple individuals')
            total = 0
            seen = set()
            with z.open(prefix+'.bim') as bim, z.open(prefix+'.bed') as bed, \
                    zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as target:
                if bed.read(3) != b'\x6c\x1b\x01':
                    raise ValueError('Expected a PLINK SNP-major BED')
                key = None
                positions, ids, alleles = [], [], []
                def flush():
                    nonlocal total
                    if not positions:
                        return
                    count = len(positions)
                    raw = bed.read(count*stride)
                    if len(raw) != count*stride:
                        raise ValueError('Truncated BED')
                    if key[0] not in range(1, 23):
                        return  # diploid autosomes only
                    if key in seen or any(a>b for a,b in zip(positions, positions[1:])):
                        raise ValueError('Expected a coordinate-sorted BIM')
                    seen.add(key)
                    total += count
                    data = (np.asarray(positions, '<u4').tobytes() +
                            np.asarray(ids, '<u8').tobytes() +
                            b''.join(alleles) + raw)
                    target.writestr('%d/%d' % key, data)
                for line in bim:
                    chrom, name, _, bp, a, b = line.split()
                    chrom = int(chrom) if chrom.isdigit() else 0
                    pos = int(bp)
                    block = (chrom, pos // BLOCK_BP)
                    if key != block:
                        flush()
                        positions, ids, alleles = [], [], []
                        key = block
                    if len(a)!=1 or len(b)!=1 or pos <= 0:
                        raise ValueError('Expected single-base variants at positive coordinates')
                    positions.append(pos)
                    ids.append(int(name[2:]) if name.startswith(b'rs') and name[2:].isdigit() else 0)
                    alleles.append(a+b)
                flush()
                if bed.read(1) or not total:
                    raise ValueError('Invalid BED length or empty panel')
                meta = dict(format='huge-ld-v1', build=build_name, population=population,
                            samples=n, variants=total, block_bp=BLOCK_BP, source_sha256=h.hexdigest())
                target.writestr('reference.json', json.dumps(meta))
            tmp.flush()
            os.replace(tmp.name, output)
            print(meta, output.stat().st_size, flush=True)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--population', required=True)
    parser.add_argument('--build', choices=['GRCh37','GRCh38'], required=True)
    args = parser.parse_args()
    build(args.source, args.output, population=args.population, build_name=args.build)

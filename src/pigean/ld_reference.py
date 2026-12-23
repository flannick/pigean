"""Local, indexed reference LD for the optional HuGE signal check.

Use unsigned dosage correlation. Missing reference information never means r=0.
"""
from collections import Counter
from contextlib import contextmanager
import csv
import gzip
from dataclasses import dataclass
from functools import lru_cache
import json
import zipfile

import numpy as np


# PLINK stores four diploid genotypes per byte, least significant pair first.
_CODES = np.array([0, np.nan, 1, 2], dtype=float)
_DECODE = _CODES[(np.arange(256)[:, None] >> np.arange(0, 8, 2)) & 3]
LEAD_P = 5e-8
MAX_PAIR_BP = 2_000_000
MIN_MAC = 20
MAX_MAF_DELTA = 0.10


@dataclass
class Match:
    status: str
    vectors: tuple = ()
    mafs: tuple = ()

    def correlation(self, other):
        """Maximum absolute r over compatible records. Unknown pairs stay unknown."""
        return max((min(1., abs(float(x @ y))) for x in self.vectors for y in other.vectors),
                   default=None)


class LDReference:
    """Read compressed blocks on demand. Never extract an archive to disk."""
    def __init__(self, path, build=None):
        self.archive = zipfile.ZipFile(path)
        try:
            meta = json.loads(self.archive.read('reference.json'))
            if (meta['format'] != 'huge-ld-v1' or meta['build'] not in ('GRCh37', 'GRCh38')
                    or not meta['population'] or not meta['source_sha256'] or meta['variants'] < 1
                    or not isinstance(meta['samples'], int) or not isinstance(meta['block_bp'], int)
                    or not 2 <= meta['samples'] <= 100000 or meta['block_bp'] <= 0):
                raise ValueError('invalid HuGE LD reference metadata')
            if build is not None and meta['build'] != build:
                raise ValueError(f"LD reference is {meta['build']}, expected {build}")
            self.meta = meta
            self.n = int(meta['samples'])
            self.stride = (self.n + 3) // 4
            self.block = lru_cache(maxsize=24)(self._read_block)
            self.counts = Counter()
            self.qc = None
        except Exception:
            self.archive.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.block.cache_clear()
        self.archive.close()

    def _read_block(self, chrom, number):
        name = f'{chrom}/{number}'
        if name not in self.archive.NameToInfo:
            return None
        size = self.archive.getinfo(name).file_size
        n, rem = divmod(size, 14 + self.stride)
        if rem or not n or size > 32 * 1024**2:
            raise ValueError(f'Invalid LD block {name}')
        raw = self.archive.read(name)
        pos = np.frombuffer(raw, '<u4', n)
        if np.any(pos[1:] < pos[:-1]) or np.any(pos // self.meta['block_bp'] != number):
            raise ValueError(f'Invalid LD positions in {name}')
        return (pos, np.frombuffer(raw, '<u8', n, 4*n),
                np.frombuffer(raw, 'S2', n, 12*n),
                np.frombuffer(raw, 'u1', offset=14*n).reshape(n, self.stride))

    def lookup(self, chrom, pos, *, freq=None, rsid=None, alleles=None):
        """A discrepancy excludes only the reference match, never the GWAS row."""
        chrom = str(chrom).lower().removeprefix('chr')
        pos = int(pos)
        block = self.block(chrom, pos // self.meta['block_bp'])
        if block is None:
            return Match('uncovered')
        positions, ids, bases, genotypes = block
        lo = int(positions.searchsorted(pos))
        hi = int(positions.searchsorted(pos, side='right'))
        if lo == hi:
            return Match('uncovered')
        candidates = list(range(lo, hi))
        if alleles:
            a, b = [s.upper() for s in alleles]
            candidates = [i for i in candidates if bases[i] in ((a+b).encode(), (b+a).encode())]
        if rsid:
            candidates = [i for i in candidates if ids[i] and int(ids[i]) == rsid]
        if not candidates:
            return Match('identity_mismatch')
        if freq is not None and not np.isnan(freq):
            if not 0 < freq < 1:
                return Match('invalid_frequency')
            freq = min(freq, 1 - freq)
        else:
            freq = None
        vectors, mafs, rejected_mafs = [], [], []
        issue = 'low_information'
        for idx in candidates:
            g = _DECODE[genotypes[idx]].reshape(-1)[:self.n]
            if not np.isfinite(g).all():
                continue
            count = g.sum()
            mac = min(count, 2 * self.n - count)
            maf = mac / (2 * self.n)
            if mac < MIN_MAC or g.max() == g.min():
                continue
            if freq is not None and abs(freq - maf) > MAX_MAF_DELTA + 1e-12:
                rejected_mafs.append(maf)
                issue = 'maf_mismatch'
                continue
            g -= g.mean()
            vectors.append(g / np.linalg.norm(g))
            mafs.append(maf)
        if not vectors:
            return Match(issue, mafs=tuple(rejected_mafs))
        return Match('ambiguous' if len(vectors) > 1 else 'matched', tuple(vectors), tuple(mafs))


def identity_reader(headers):
    """Use optional unambiguous GWAS columns. No harmonization is needed for |r|."""
    columns = {k.upper(): i for i, k in enumerate(headers)}
    rid = columns.get('RSID', columns.get('ID'))
    pair = next(((columns[a], columns[b]) for a, b in
                 [('REF','ALT'), ('A1','A2'), ('EA','NEA')] if a in columns and b in columns), None)
    if rid is None and pair is None:
        return None

    def identity(row):
        name = row[rid].lower() if rid is not None and rid < len(row) else ''
        rsid = int(name[2:]) if name.startswith('rs') and name[2:].isdigit() else None
        alleles = None
        if pair and max(pair) < len(row):
            values = tuple(row[i].upper() for i in pair)
            if not any(v in ('', '.', 'NA') for v in values):
                alleles = values
        return rsid, alleles
    return identity


def maf_compatible(a, b, minimum):
    """Apply the same bound on |r| as HuGE's native window rule."""
    if not np.isfinite(a) or not np.isfinite(b):
        return True
    lo, hi = sorted((min(a, 1-a), min(b, 1-b)))
    return lo * (1-hi) >= minimum**2 * hi * (1-lo)


def native_groups(p, mask_for):
    """Assign each retained variant to the first significant peak that claims it."""
    live = np.ones(len(p), dtype=bool)
    order = np.flatnonzero(p <= LEAD_P)
    calls = {}
    for i in order[np.argsort(p[order], kind='stable')]:
        if not live[i]:
            continue
        idx = np.flatnonzero(live & mask_for(i))
        live[idx] = False
        calls[i] = idx

    return calls


def group_leads(panel, chrom, pos, p, freq, identities, mask_for, threshold=None, min_ld=0.5):
    """Reproduce native significant groups, then test their leads in native order.

    A lead may join a stronger representative directly, never via a chain of
    weaker neighbors. Only union the two original masks, not the gap between.
    """
    counts = panel.counts
    calls = native_groups(p, mask_for)
    matched = {}
    for i in sorted(calls):
        rsid, alleles = identities[i] if identities is not None else (None, None)
        f = freq[i] if freq is not None else None
        m = panel.lookup(chrom, pos[i], freq=f, rsid=rsid, alleles=alleles)
        matched[i] = m
        counts['leads'] += 1
        counts[m.status] += 1
        if f is not None and np.isfinite(f) and (m.vectors or m.status == 'maf_mismatch'):
            counts['maf_compared'] += 1

    groups = {}
    for i, idx in calls.items():
        best = None
        best_r2 = -1
        for j in groups:
            if abs(pos[i] - pos[j]) > MAX_PAIR_BP or pos[i] == pos[j]:
                continue
            r = matched[i].correlation(matched[j])
            if r is None:
                counts['unknown_pairs'] += 1
                continue
            if freq is not None and not maf_compatible(freq[i], freq[j], min_ld):
                counts['maf_incompatible_pairs'] += 1
                continue
            counts['usable_pairs'] += 1
            if r*r > best_r2:
                best, best_r2 = j, r*r
        merge = threshold is not None and best is not None and best_r2 >= threshold
        if panel.qc is not None:
            m = matched[i]
            maf = freq[i] if freq is not None else None
            panel.qc.writerow([
                chrom, int(pos[i]), p[i], len(idx), m.status,
                'NA' if maf is None or not 0 <= maf <= 1 else min(maf, 1-maf),
                ','.join(f'{v:.8g}' for v in m.mafs) or 'NA',
                int(pos[best]) if best is not None else 'NA',
                best_r2 if best is not None else 'NA',
                int(pos[best]) if merge else 'NA', 'NA', 'NA', 'NA', 'off',
            ])
        if merge:
            groups[best].append(idx)
            counts['merged'] += 1
        else:
            groups[i] = [idx]
    return {i: np.concatenate(chunks) for i, chunks in groups.items()}


def report(panel, threshold, state, log, warn, mode="audit"):
    fields = ('leads', 'matched', 'ambiguous', 'uncovered', 'identity_mismatch',
              'low_information', 'invalid_frequency', 'maf_compared', 'maf_mismatch',
              'unknown_pairs', 'maf_incompatible_pairs', 'usable_pairs', 'merged', 'discounted', 'split', 'credible_set_chromosomes_skipped')
    values = {k: panel.counts[k] for k in fields}
    values.update({k: panel.meta[k] for k in ('build','population','samples','source_sha256')})
    values.update(min_mac=MIN_MAC, max_maf_delta=MAX_MAF_DELTA, lead_p=LEAD_P, max_pair_bp=MAX_PAIR_BP)
    values['merge_r2'] = threshold if threshold is not None else 'off'
    values['mode'] = mode if threshold is None else 'merge'
    state._record_params({'ld_reference_' + k: v for k, v in values.items()})
    log('HuGE LD reference ' + json.dumps(values, sort_keys=True))
    if values['maf_mismatch'] or values['identity_mismatch'] or values['invalid_frequency']:
        warn('LD reference mismatch on significant leads. Check build, alleles, frequency and panel ancestry. Unreliable matches retain native grouping.')
    if values['leads'] and not (values['matched'] or values['ambiguous']):
        warn('No usable LD reference matches. Check the reference population and genome build.')


@contextmanager
def open_reference(path, build, bail, qc_path=None):
    try:
        panel = LDReference(path, build)
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        bail(f'Cannot read --ld-reference {path}: {exc}')
        return
    with panel:
        if qc_path is None:
            yield panel
            return
        opener = gzip.open if str(qc_path).endswith('.gz') else open
        with opener(qc_path, 'wt', newline='') as stream:
            panel.qc = csv.writer(stream, delimiter='\t', lineterminator='\n')
            panel.qc.writerow(['chrom', 'pos', 'p', 'native_group_size', 'status', 'gwas_maf',
                               'panel_mafs', 'best_prior_pos', 'best_r2', 'merged_into_pos',
                               'discount_residual', 'secondary_pos', 'secondary_residual', 'split_status'])
            yield panel

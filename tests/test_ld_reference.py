"""Small PLINK fixture with duplicated positions and both genotype orientations."""
import json
from pathlib import Path
import runpy
import zipfile

import numpy as np
import pytest

from pigean.ld_reference import LDReference


@pytest.fixture
def panel(tmp_path):
    path = tmp_path / 'ref.ld'
    # 41 samples exercises padding of the last BED byte.
    x = [0, 1, 2, 1]*10+[0]
    y = [1, 0, 1, 2]*10+[1]
    rows = [(100, x, 'A G'), (200, [2-i for i in x], 'A C'),
            (200, y, 'G T'), (300, [0]*40+[1], 'C T'), (400, [1]*41,'T C'),
            (250000, y,'C T'), (250001, [None]+x[1:], 'T G')]
    def encode(g):
        codes = {0:0, None:1, 1:2, 2:3}
        return bytes(sum(codes[v] << (2*j) for j,v in enumerate(g[i:i+4]))
                     for i in range(0,len(g),4))
    source = tmp_path / 'example.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('ref.fam', 'F I 0 0 0 -9\n'*len(x))
        archive.writestr('ref.bim', ''.join(f'1 rs{i} 0 {pos} {ab}\n'
                                            for i,(pos,g,ab) in enumerate(rows,1)))
        archive.writestr('ref.bed', b'\x6c\x1b\x01'+b''.join(encode(g) for _,g,_ in rows))
    build = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/build_ld_reference.py'))['build']
    build(source, path, population='fixture', build_name='GRCh37')
    return path


def test_dosage_and_matching(panel):
    with LDReference(panel) as ref:
        x = ref.lookup('chr1',100)
        assert x.mafs == pytest.approx((40/82,))
        mixed = ref.lookup(1,200)
        assert mixed.status == 'ambiguous'
        assert x.correlation(mixed) == pytest.approx(1)
        assert x.correlation(ref.lookup(1,200,rsid=3)) == pytest.approx(0, abs=1e-12)
        assert x.correlation(ref.lookup(1,200,alleles=('C','A'))) == pytest.approx(1)
        assert ref.lookup(1,200,rsid=2,alleles=('T','G')).status == 'identity_mismatch'
        assert ref.lookup(1,250000).status == 'matched'
        assert ref.lookup(1,250001).status == 'low_information'
        assert ref.lookup(1,300).status == ref.lookup(1,400).status == 'low_information'
        assert x.correlation(ref.lookup(1,301)) is None
        assert x.correlation(ref.lookup(2,100)) is None


def test_frequency_checks(panel):
    with LDReference(panel) as ref:
        for f in (40/82, 42/82, 40/82-.10, None, np.nan):
            assert ref.lookup('1',100,freq=f).status == 'matched'
        assert ref.lookup(1,100,freq=.1).status == 'maf_mismatch'
        for f in (0,1,-1,np.inf):
            assert ref.lookup(1,100,freq=f).status == 'invalid_frequency'
    with pytest.raises(ValueError, match='GRCh38'):
        LDReference(panel,build='GRCh38')


def test_lead_merging_preserves_native_membership_and_fallback(panel):
    from pigean.ld_reference import group_leads
    pos = np.array([100,110,150,200,210,300])
    p = np.array([1e-30,1e-6,1e-15,1e-20,1e-7,1e-14])
    groups = {0:[0,1], 2:[2], 3:[3,4], 5:[5]}

    def mask(i):
        return np.isin(np.arange(len(pos)),groups[i])

    with LDReference(panel) as ref:
        assert set(group_leads(ref,1,pos,p,None,None,mask,None)) == set(groups)
        result = group_leads(ref,1,pos,p,None,None,mask,.8)
        assert set(result) == {0,2,5}
        assert result[0].tolist() == [0,1,3,4]
        # Position 150 is between the two but remains in its own group.
        assert sorted(np.concatenate(list(result.values()))) == list(range(6))
        assert ref.counts['merged'] == 1
        freq = np.array([.01,.5,.5,.5,.5,.5])
        assert set(group_leads(ref,1,pos,p,freq,None,mask,.8)) == set(groups)
        assert ref.counts['maf_mismatch'] == 1
        identities = [(None,None)]*6
        identities[3] = (3,('G','T'))
        assert set(group_leads(ref,1,pos,p,None,identities,mask,.8)) == set(groups)


def test_identity_columns():
    from pigean.ld_reference import identity_reader
    read = identity_reader(['POS','ID','A1','A2'])
    assert read(['100','rs1','a','g']) == (1,('A','G'))
    assert read(['100','1:100:A:G','.','NA']) == (None,None)
    assert identity_reader(['CHROM','POS','P','N']) is None


def test_qc_table_and_native_frequency_bound(panel, tmp_path):
    import csv
    import gzip
    from pigean.ld_reference import group_leads, open_reference, maf_compatible

    assert not maf_compatible(.01, .12, .5)
    assert maf_compatible(.88, .12, .5)
    assert maf_compatible(.01, np.nan, .5)
    pos = np.array([100, 200, 250000])
    p = np.array([1e-31, 1e-20, 1e-10])
    path = tmp_path / 'qc.tsv.gz'
    with open_reference(panel, 'GRCh37', pytest.fail, path) as ref:
        group_leads(ref, 1, pos, p, np.array([.5, .5, .1]), None,
                    lambda i: pos == pos[i], .8)
    with gzip.open(path, 'rt') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    assert [row['merged_into_pos'] for row in rows] == ['NA', '100', 'NA']
    assert float(rows[1]['best_r2']) == pytest.approx(1)
    assert rows[2]['status'] == 'maf_mismatch'
    assert float(rows[2]['panel_mafs']) == pytest.approx(.5)
    assert rows[2]['best_r2'] == 'NA'


def test_cli_audit_preserves_gwas_scores(panel, tmp_path, capfd):
    """Check autodetection and record alignment after sorting and variant QC."""
    import csv
    import gzip
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    data = root / 'tests/data'
    gwas = tmp_path / 'gwas.tsv.gz'
    source = data / 't2d_smoke/T2D.p_lt_1e-6.chrom_pos.sumstats.tsv.gz'
    with gzip.open(source, 'rt') as f, gzip.open(gwas, 'wt') as out:
        assert next(f).split() == ['CHROM', 'POS', 'P', 'N']
        out.write('CHROM\tPOS\tP\tN\tMAF\tA1\tA2\tRSID\n')
        for line in f:
            out.write(line.rstrip() + '\tNA\t.\t.\t.\n')
        # The low-N row should be filtered before resolving identity.
        out.write('1\t100\t1e-55\t2\t.02\tA\tT\trs2\n')
        out.write('1\t100\t1e-45\t3195840\t.51\tG\tA\trs1\n')

    qc = tmp_path / 'qc.tsv.gz'
    def run(name, *options):
        gs = tmp_path / f'{name}.gs.gz'
        cmd = [sys.executable, '-m', 'pigean', 'huge', '--deterministic',
               '--gwas-in', str(gwas), '--gene-loc-file-huge',
               str(data/'model_small/NCBI37.3.plink.gene.loc'), '--no-correct-huge',
               '--gene-stats-out', str(gs), *options]
        subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONPATH=str(root/'src')))
        with gzip.open(gs) as f:
            return f.read()

    baseline = run('baseline')
    assert baseline == run('default', '--ld-reference', str(panel),
                           '--ld-reference-build', 'GRCh37')
    out, err = capfd.readouterr()
    prefix = 'HuGE LD reference '
    reports = [json.loads(line.split(prefix, 1)[1]) for line in (out + err).splitlines()
               if prefix in line]
    assert [report['mode'] for report in reports] == ['shared']
    for mode in ('audit', 'shared', 'combined'):
        assert baseline == run(mode, '--ld-reference', str(panel), '--ld-mode', mode,
                               '--ld-qc-out', str(qc))
    with gzip.open(qc, 'rt') as f:
        row, = [r for r in csv.DictReader(f, delimiter='\t') if r['chrom']=='1' and r['pos']=='100']
    assert row['status'] == 'matched'
    assert float(row['gwas_maf']) == pytest.approx(.49)


def test_bad_panel_and_unavailable_ld(panel, tmp_path):
    from pigean.ld_reference import open_reference

    def bail(message):
        raise ValueError(message)

    missing = tmp_path/'unavailable.ld'
    with pytest.raises(ValueError, match='Cannot read --ld-reference'):
        with open_reference(missing, None, bail):
            pytest.fail("Missing LD panel unexpectedly accepted")
    malformed = tmp_path/'bad.ld'
    with zipfile.ZipFile(malformed, 'w') as z:
        z.writestr('reference.json', json.dumps({'format':'invalid'}))
    with pytest.raises(ValueError, match='Cannot read --ld-reference'):
        with open_reference(malformed, None, bail):
            pytest.fail("Invalid LD panel unexpectedly accepted")


def test_shared_budget_and_duplicate_invariance():
    from pigean.ld_signals import allocate, share_columns
    base = {1: 1., 2: 3.}
    child = (.5, {2: 1., 3: 1.})
    assert allocate(base, [(1., base)]) == base
    assert allocate(base, []) == base
    assert allocate({}, [child]) == {}
    expected = allocate(base, [child])
    assert allocate(base, [child, child]) == expected
    assert sum(expected.values()) == pytest.approx(4.)
    assert 0 < expected[3] < 4./3
    rows, cols, vals = share_columns([1,2,2,3,9], [0,0,1,1,2], [1.,3.,1.,1.,17.], {0: {1: .5}})
    assert {r: v for r,c,v in zip(rows,cols,vals) if c == 0} == expected
    assert [(r,v) for r,c,v in zip(rows,cols,vals) if c == 2] == [(9,17.)]


def test_unsigned_bound_and_neighbor_veto():
    from pigean.ld_signals import prediction_bound, tag_scores
    x, y, z = np.linalg.qr(np.random.default_rng(4).normal(size=(251,3)))[0].T
    tag = .1*x + .8*y + np.sqrt(.35)*z
    r, excess = tag_scores(x,tag[None,:],20.,12.)
    pred, scale = prediction_bound(x[None,:],tag,np.array([20.]))
    assert pred == pytest.approx(2.)
    assert (12.-pred)/scale == pytest.approx(excess[0])
    assert excess[0] > 5.45
    for sign in (1,-1):
        pred, scale = prediction_bound(np.stack([x,sign*y]),tag,np.array([20.,13.]))
        assert pred > 12.
    assert prediction_bound(np.stack([x,x]),tag,np.ones(2)) is None


def test_planned_split_is_disjoint_and_abstains_on_censoring(panel):
    from pigean.ld_signals import plan_signals
    pos = np.array([100,200,250000,250001])
    p = np.array([1.e-40,1.e-8,1.e-22,.1])
    with LDReference(panel) as ref:
        def plan():
            return plan_signals(ref,1,pos,p,None,None,lambda i: np.ones(4,bool),{},True)
        call = plan()
        assert call.children == {0:2}
        assert call.take(0).tolist() == [0,1,3]
        assert call.pending == 2
        assert call.take(2).tolist() == [2]
        assert call.pending is None
        p[0] = 1.e-250
        assert not plan().children


def test_plan_only_discounts_compatible_chromosome_matches(panel):
    from pigean.ld_signals import plan_signals
    pos = np.array([100,200,250000])
    p = np.array([1.e-40,1.e-40*(1.+1.e-8),1.e-14])
    with LDReference(panel) as ref:
        def plan(ids):
            return plan_signals(ref,1,pos,p,None,ids,lambda i: pos == pos[i],{},False)
        assert not plan(None).links
        calls = plan([(None,None),(2,None),(None,None)])
        assert list(calls.links) == [1]
        assert calls.links[1][0] == 0
        assert calls.links[1][1] == pytest.approx(1.)
        assert len(calls.groups) == 3


def test_secondary_partition_and_missing_neighbor(panel):
    from pigean.ld_signals import plan_signals
    pos = np.array([100, 250000, 250001])
    p = np.array([1.e-40, 1.e-20, 1.e-10])
    with LDReference(panel) as ref:
        def plan(values, split):
            return plan_signals(ref, 1, pos, values, None, None,
                                lambda i: (pos < 250001) if i == 0 else (pos == pos[i]),
                                {}, split)
        assert not plan(p, False).children
        assert not plan(p, True).children  # Third lead has no usable LD.
        p[2] = .01
        result = plan(p, True)
        assert result.children == {0: 1}
        assert result.take(0).tolist() == [0] and result.pending == 1
        assert result.take(1).tolist() == [1] and result.pending is None
        p[0] = 1.e-250
        assert not plan(p, True).children

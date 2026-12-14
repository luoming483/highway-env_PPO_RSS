"""Check revised artifacts, unchanged raw data and C1 reproducibility."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image
import simulate as sim
OUT=sim.OUT
def check_base_runs(data):
    metrics = pd.read_csv(data / 'run_metrics.csv')
    assert len(metrics) == 363
    groups = metrics.groupby(['scenario', 'seed'])
    assert len(groups) == 121
    fields = ['initial_rear_speed', 'initial_rear_gap', 'initial_front_speed']
    for key, group in groups:
        assert set(group.method) == {'M1', 'M2', 'M3'}, key
        assert not group[fields].isna().any().any(), key
        assert (group[fields].nunique() == 1).all(), key

    rows, _, _ = sim.run('base', 0, 'M1', dict(rv=22., gap=25., fv=15.))
    expected = pd.read_csv(data / 'trajectory_base_0_M1.csv')
    actual = pd.DataFrame(rows)
    assert actual.vehicle.tolist() == expected.vehicle.tolist()
    columns = ['t', 's', 'd', 'v', 'a', 'heading']
    np.testing.assert_allclose(actual[columns], expected[columns], rtol=0, atol=1e-10)
    assert sim.rectangle_overlap(0, 0, 0, 0, 0)
    assert not sim.rectangle_overlap(0, 0, 0, sim.L, 0)
    assert not sim.rectangle_overlap(0, 0, 0, 0, sim.W)


def main():
    qa = OUT / 'qa'
    qa.mkdir(parents=True, exist_ok=True)
    data = OUT / 'data'
    checks = []
    portable = data / 'revision_integrity_manifest.json'
    historical = OUT / 'archive_before_c1_revision/original_hashes.json'
    manifest = {}
    unchanged = None
    if portable.exists() or historical.exists():
        source = portable if portable.exists() else historical
        root = OUT if source == portable else Path(sim.__file__).resolve().parents[2]
        manifest = json.loads(source.read_text(encoding='utf-8'))
        for name, digest in manifest.items():
            path = root / name.replace('\\', '/')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        unchanged = True
    base_available = (data / 'run_metrics.csv').exists()
    if base_available:
        check_base_runs(data)
    original=pd.read_csv(data/'trajectory_C1_0_M1.csv')
    rows,cs,metrics=sim.run('C1',0,'M1',dict(rv=25.,gap=16.,fv=15.))
    assert np.allclose(pd.DataFrame(rows)[['s','d','v','a']],original[['s','d','v','a']],rtol=0,atol=1e-10)
    for vid,g in original.groupby('vehicle'):
        t=np.diff(g.t);assert np.allclose(t,.2)
        assert np.allclose(g.v.to_numpy()[1:],g.v.to_numpy()[:-1]+g.a.to_numpy()[:-1]*t,atol=1e-9)
        assert np.allclose(g.s.to_numpy()[1:],g.s.to_numpy()[:-1]+g.v.to_numpy()[:-1]*t+.5*g.a.to_numpy()[:-1]*t*t,atol=1e-9)
    for p in sorted((OUT/'figs').glob('*.pdf')):
        doc=pymupdf.open(p);page=doc[0];text=page.get_text()
        assert abs(page.rect.width*2.54/72-14.6)<.001
        assert not page.get_images() and all(doc.extract_font(f[0])[3] for f in page.get_fonts())
        assert '\ufffd' not in text and any('\u4e00'<=c<='\u9fff' for c in text)
        assert '<text' in p.with_suffix('.svg').read_text(encoding='utf-8')
        dpi=Image.open(p.with_suffix('.png')).info['dpi'][0];assert abs(dpi-600)<.1
        # Check text bounding boxes against paper boundaries as well as visual QA.
        bad=[]
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    box=pymupdf.Rect(span['bbox'])
                    if box.x0<-.5 or box.y0<-.5 or box.x1>page.rect.width+.5 or box.y1>page.rect.height+.5:bad.append(span['text'])
        assert not bad,(p.name,bad)
        if '2_11_' in p.name:assert all(x in text for x in ['保持','左换道','右换道','通过复核','最优方案'])
        page.get_pixmap(matrix=pymupdf.Matrix(2,2)).save(qa/(p.stem+'_revision.png'))
        page.get_pixmap(matrix=pymupdf.Matrix(2,2)).save(qa/(p.stem+'_200pct.png'))
        checks.append(dict(file=p.name,width_cm=14.6,embedded_fonts=True,vector=True,editable_svg=True,png_dpi=dpi,text_inside_page=True))
    stat=json.loads((data/'figure_statistics_revision.json').read_text(encoding='utf-8'))
    s=pd.read_csv(data/'C1_safety_series.csv');assert np.isclose(s.g_RE_active.min(),stat['C1']['g_RE_min_active'])
    assert np.isclose(s.ttc_RE_active.min(),stat['C1']['ttc_RE_min_active'])
    summary=pd.read_csv(data/'metric_summary_revision.csv')
    assert len(summary)==42 and set(summary.n_paired)=={30,120}
    assert (summary.q1<=summary['median']).all() and (summary['median']<=summary.q3).all()
    result=dict(original_hashes_unchanged=unchanged,base_checks="PASS" if base_available else None,hash_count=len(manifest),C1_replay='PASS',C1_kinematics='PASS',
        C1_acceptance=stat['C1']['acceptance'],figure_checks=checks,boxplot_stats='PASS')
    (qa/'revision_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))
if __name__=='__main__':main()

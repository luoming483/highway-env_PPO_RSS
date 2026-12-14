"""Add only C1; do not alter the original simulation or batch output."""
import hashlib,json
from pathlib import Path
import simulate as sim
def main():
    params=dict(rv=25.,gap=16.,fv=15.)
    rows,cs,metric=sim.run('C1',0,'M1',params)
    for name,values in [('trajectory_C1_0_M1.csv',rows),('candidates_C1.csv',cs),('run_metrics_C1.csv',[metric])]:sim.write_csv(sim.OUT/'data'/name,values)
    p=dict(date='2026-11-23',ego_initial_speed=20.,parameters=params,seed=0,method='M1',simulation_sha256=hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest())
    (sim.OUT/'data/provenance_C1.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    print(json.dumps(metric,default=float))
if __name__=='__main__':main()

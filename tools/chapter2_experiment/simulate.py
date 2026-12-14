"""New, idealised Chapter 2 simulation. No pre-existing results are relabelled.

QP: convex quadratic cost with affine two-parameter motion, solved by SLSQP
with exact objective/constraint Jacobians. GA: real-valued, elite/tournament/
blend/mutation. Ground-truth rear vehicle uses the same GA response model for
all three methods, responding to the FINAL executed ego plan. No tuned results.
"""
import argparse, csv, json, time, hashlib, os
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from contextvars import ContextVar

# Chapter 3 changes only these objective weights, scoped to one planning call.
# Defaults reproduce Chapter 2. Constraints, candidate enumeration and GA stay fixed.
EGO_WEIGHTS=ContextVar('ego_objective_weights',default=(1.,.15,.2))

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('CHAPTER2_OUTPUT',ROOT/'runs/chapter2_1113'))
DT=.2; H=8.; N=round(H/DT); T=np.arange(N+1)*DT
L=4.8; W=1.9; TL=3.; D0=5.; TAU=2.; DES=25.; ROAD=200.
B=np.column_stack((np.ones(N),-T[:-1]))
VM=np.vstack((np.zeros(2),np.cumsum(B*DT,axis=0)))
SM=np.vstack((np.zeros(2),np.cumsum(VM[:-1]*DT+.5*B*DT**2,axis=0)))
CONFIG=dict(dt=DT,horizon=H,lane_width=3.5,length=L,width=W,lane_change_duration=TL,
    start_times=[0,.5,1,1.5,2],desired_speed=DES,road_length=ROAD,safe_gap=D0,ttc_threshold=2.,
    tau=TAU,ego_a_bounds=[-3,2],lambda_bounds=[-.8,.8],rear_a_bounds=[-4,2],
    speed_bounds=[0,35],ga_population=24,ga_generations=20,ga_elites=2,
    ego_cost={'speed':1.,'accel':.15,'jerk':.2,'lane_change':.025,'start_delay':.005},
    rear_cost={'gap_deficit':30.,'ttc_deficit':10.,'collision':10000.,'speed':1.,'accel':.1,'jerk':.1},
    parameter_source='New explicit experimental choices; chapter does not specify numeric values',
    world_model='Ideal Frenet point motion with oriented rectangle collision checks; GA-controlled simulated rear, not human-driver validation',
    methods={'M1':'nominal QP -> GA response -> one QP update -> safety check',
             'M2':'one QP, constant-speed rear forecast, no feedback',
             'M3':'one QP, current-acceleration rear forecast, no response search'})

def write_csv(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def motion(s,v,theta):return s+v*T+SM@theta,v+VM@theta,B@theta

def lateral(now,start,target):
    if start is None:return np.full(N+1,target),np.zeros(N+1)
    z=np.clip((now+T-start)/TL,0,1)
    d=1.75+(target-1.75)*(10*z**3-15*z**4+6*z**5)
    dd=(target-1.75)*(30*z**2-60*z**3+30*z**4)/TL
    return d,dd

def ttc(g,closing):
    return np.divide(g,closing,out=np.full_like(g,np.nan,dtype=float),where=(g>0)&(closing>1e-8))

def rectangle_overlap(x,y,heading,ox,oy):
    # Separating axis theorem, one oriented ego and one road-aligned other.
    c=np.cos(heading);s=np.sin(heading);dx=ox-x;dy=oy-y
    return ((np.abs(dx)<L/2+L/2*np.abs(c)+W/2*np.abs(s)) &
            (np.abs(dy)<W/2+L/2*np.abs(s)+W/2*np.abs(c)) &
            (np.abs(dx*c+dy*s)<L/2+L/2*np.abs(c)+W/2*np.abs(s)) &
            (np.abs(-dx*s+dy*c)<W/2+L/2*np.abs(s)+W/2*np.abs(c)))

def qp(ego,d,others):
    s,v,prev=ego
    wv,wa,wj=EGO_WEIGHTS.get()
    # Sum of normalised stage costs. Every candidate uses the same horizon.
    Q=wv*(VM.T@VM/((N+1)*DES**2))+wa*(B.T@B)/(N*9)+wj*np.diag([0.,1.])
    q=wv*(2*VM.T@np.full(N+1,(v-DES))/((N+1)*DES**2))
    A=np.vstack((VM,-VM,B,-B)); b=np.r_[np.full(N+1,35-v),np.full(N+1,v),np.full(N,2.),np.full(N,3.)]
    for os,ov,od in others:
        active=np.abs(d-od)<W
        if not np.any(active):continue
        ahead=os[0]>=s
        gm= -SM if ahead else SM
        g0=os-s-v*T-L if ahead else s+v*T-os-L
        cm=VM if ahead else -VM
        c0=v-ov if ahead else ov-v
        # g >= d0 + tau*max(closing,0) via two equivalent affine bounds.
        A=np.vstack((A,-gm[active],(TAU*cm-gm)[active]))
        b=np.r_[b,(g0-D0)[active],(g0-D0-TAU*c0)[active]]
    result=minimize(lambda z:z@Q@z+q@z,np.array([np.clip(prev,-3,2),0.]),
        jac=lambda z:2*Q@z+q,method='SLSQP',bounds=[(max(-3,prev-.8),min(2,prev+.8)),(-.8,.8)],
        constraints={'type':'ineq','fun':lambda z:b-A@z,'jac':lambda z:-A},
        options={'ftol':1e-9,'maxiter':70})
    feasible=bool(result.success and np.max(A@result.x-b)<1e-6)
    return result.x,feasible

def ga(rear,es,ev,ed,rng):
    rs,rv,ra=rear
    pop=rng.uniform([-4,-.8],[2,.8],(24,2));pop[:4]=[[0,0],[-1,0],[-2,0],[1,0]]
    active=np.abs(ed-5.25)<W
    def fitness(z):
        ss=rs+rv*T[None,:]+z@SM.T; vv=rv+z@VM.T; aa=z@B.T
        gap=es-ss-L; closing=vv-ev
        deficit=np.maximum(0,D0-gap)/D0
        times=np.divide(gap,closing,out=np.full_like(gap,np.inf),where=(gap>0)&(closing>1e-8))
        risk=np.max(np.where(active,deficit**2,0),axis=1)
        risk_t=np.max(np.where(active,(np.maximum(0,2-times)/2)**2,0),axis=1)
        col=np.any((np.abs(es-ss)<L)&active,axis=1)
        violation=np.maximum(-vv,0).sum(axis=1)+np.maximum(vv-35,0).sum(axis=1)+np.maximum(-4-aa,0).sum(axis=1)+np.maximum(aa-2,0).sum(axis=1)
        return 30*risk+10*risk_t+10000*col+np.mean(((vv-DES)/DES)**2,axis=1)+.1*np.mean((aa/4)**2,axis=1)+.1*z[:,1]**2+1e5*violation
    for _ in range(20):
        f=fitness(pop);elite=pop[np.argsort(f)[:2]]
        ids=rng.integers(0,len(pop),(44,3));parents=pop[ids[np.arange(44),np.argmin(f[ids],axis=1)]]
        alpha=rng.uniform(0,1,(22,1)); kids=alpha*parents[:22]+(1-alpha)*parents[22:]
        kids+=rng.normal(0,[.3,.08],kids.shape)*(rng.random(kids.shape)<.3)
        pop=np.vstack((elite,np.clip(kids,[-4,-.8],[2,.8])))
    z=pop[np.argmin(fitness(pop))]
    return motion(rs,rv,z),z

def safety(es,ev,ed,others):
    gaps=[];times=[];collision=False;ok=True
    for os,ov,od in others:
        active=np.abs(ed-od)<W
        if not active.any():continue
        ahead=os[0]>=es[0];g=os-es-L if ahead else es-os-L
        closing=ev-ov if ahead else ov-ev
        ts=ttc(g,closing); gaps.extend(g[active]);times.extend(ts[active & np.isfinite(ts)])
        heading=np.arctan2(np.gradient(ed,DT),np.maximum(ev,1e-9))
        collision |= bool(np.any(rectangle_overlap(es,ed,heading,os,od)))
        ok &= bool(np.all(g[active]>=D0-1e-5) and np.all(ts[active & np.isfinite(ts)]>=2-1e-5))
    return ok and not collision,min(gaps,default=np.nan),min(times,default=np.nan)

def plan(ego,rear,front,current,now,method,rng,locked=None):
    wv,wa,wj=EGO_WEIGHTS.get()
    if locked is None: choices=[('KEEP',None,1.75)]+[(m,now+st,d) for m,d in [('LEFT',5.25),('RIGHT',-1.75)] for st in CONFIG['start_times']]
    else:choices=[locked]
    result=[]
    for m,start,target in choices:
        d,dd=lateral(now,start,target)
        fs,fv=front;cs,cv=current
        others=[(fs+fv*T,np.full(N+1,fv),5.25),(cs+cv*T,np.full(N+1,cv),1.75)]
        # Right lane unavailable in the main two-lane experiment. Retain logged
        # entries with explicit rejection, never fabricate a numerical cost.
        if target<0:
            result.append(dict(maneuver=m,t_s=start,total_cost=np.nan,min_ttc=np.nan,min_gap=np.nan,safe=False,reason='lane_unavailable',theta=None));continue
        nominal=motion(rear[0],rear[1],[rear[2] if method=='M3' else 0.,0.])
        theta,ok=qp(ego,d,others+[(nominal[0],nominal[1],5.25)])
        es,ev,ea=motion(ego[0],ego[1],theta)
        predicted=nominal
        if ok and method=='M1':
            predicted,_=ga(rear,es,ev,d,rng)
            theta,ok=qp(ego,d,others+[(predicted[0],predicted[1],5.25)])
            es,ev,ea=motion(ego[0],ego[1],theta)
        verified,mg,mt=safety(es,ev,d,others+[(predicted[0],predicted[1],5.25)])
        cost=float(wv*np.mean(((ev-DES)/DES)**2)+wa*np.mean((ea/3)**2)+wj*theta[1]**2+.025*(m!='KEEP')+.005*max(0,(start or now)-now))
        result.append(dict(maneuver=m,t_s=start,total_cost=cost,min_ttc=mt,min_gap=mg,safe=ok and verified,reason='ok' if ok and verified else 'constraint_failed',theta=theta,es=es,ev=ev,ea=ea,ed=d,dd=dd,target=target))
    valid=[r for r in result if r['safe']]
    best=min(valid,key=lambda r:r['total_cost']) if valid else None
    return best,result

def run(scenario,seed,method,params):
    rng=np.random.default_rng(seed+1000)
    ego=np.array([0.,20.,0.]);rear=np.array([-params['gap']-L,params['rv'],0.]);front=[85.,25.];current=[45.,params['fv']]
    locked=None;rows=[];candidates=[];start=None;finished=False;fallbacks=0
    for block in range(30):
        now=float(block)
        best,scored=plan(ego,rear,front,current,now,method,rng,locked)
        if block==0:
            for r in scored:
                candidates.append({k:r[k] for k in ['maneuver','t_s','total_cost','min_ttc','min_gap','safe','reason']} | {'selected':r is best,'scenario':scenario,'seed':seed,'method':method})
        if best is None:
            fallbacks+=1
            target=locked[2] if locked else 1.75
            d,dd=lateral(now,locked[1] if locked else None,target)
            z=np.array([max(-ego[1],-3.,ego[2]-.8),0.]);es,ev,ea=motion(ego[0],ego[1],z)
        else:
            es,ev,ea,d,dd=best['es'],best['ev'],best['ea'],best['ed'],best['dd']
            if best['maneuver']!='KEEP' and locked is None:
                locked=(best['maneuver'],best['t_s'],best['target']);start=best['t_s']
        # Actual rear response recomputed against the final plan for ALL methods.
        (rs,rv,ra),rz=ga(rear,es,ev,d,np.random.default_rng(seed*100+block+77))
        for k in range(5):
            tt=now+k*DT
            for vid,ss,vv,aa,yy,heading in [
                ('EV',es[k],ev[k],ea[k],d[k],np.arctan2(dd[k],max(ev[k],1e-9))),
                ('RV1',rs[k],rv[k],ra[k],5.25,0.),
                ('FV1',front[0]+front[1]*k*DT,front[1],0.,5.25,0.),
                ('FV2',current[0]+current[1]*k*DT,current[1],0.,1.75,0.)]:
                rows.append(dict(scenario=scenario,seed=seed,method=method,t=tt,vehicle=vid,s=float(ss),d=float(yy),v=float(vv),a=float(aa),heading=float(heading),length=L,width=W,t_s=start if start is not None else '',T_l=TL))
        ego=np.array([es[5],ev[5],ea[4]]);rear=np.array([rs[5],rv[5],ra[4]])
        front[0]+=front[1];current[0]+=current[1]
        if ego[0]>=ROAD:finished=True;break
    evrows=[r for r in rows if r['vehicle']=='EV'];rr=[r for r in rows if r['vehicle']=='RV1']
    er=np.array([[r[k] for k in ['t','s','d','v','a','heading']] for r in evrows]);re=np.array([[r[k] for k in ['s','v','a']] for r in rr])
    # Travel time from the exact executed polynomial segment crossing 200 m.
    if finished:
        from scipy.optimize import brentq
        # final block starts at es[0]; each discrete segment has constant acceleration.
        idx=next(k for k in range(1,6) if es[k]>=ROAD)
        u=brentq(lambda u:es[idx-1]+ev[idx-1]*u+.5*ea[idx-1]*u*u-ROAD,0,DT)
        travel=now+(idx-1)*DT+u
    else:travel=np.nan
    observed=er[:,0]<=travel if finished else np.ones(len(er),dtype=bool)
    er=er[observed];re=re[observed]
    active=np.abs(er[:,2]-5.25)<W
    gap=er[:,1]-re[:,0]-L;times=ttc(gap,re[:,1]-er[:,3])
    # Include every nearby vehicle for collision and minimum relevant net gap.
    allg=[];allt=[];coll=np.zeros(len(er),bool)
    for vid in ['RV1','FV1','FV2']:
        vr=[r for r in rows if r['vehicle']==vid];ss=np.array([r['s'] for r in vr])[observed];dd=np.array([r['d'] for r in vr])[observed];vv=np.array([r['v'] for r in vr])[observed];act=np.abs(er[:,2]-dd)<W
        # Metrics use the actual oriented rectangle's longitudinal projection.
        extent=(L*np.abs(np.cos(er[:,5]))+W*np.abs(np.sin(er[:,5])))/2
        act=np.abs(er[:,2]-dd)<(W+L*np.abs(np.sin(er[:,5]))+W*np.abs(np.cos(er[:,5])))/2
        gg=np.abs(ss-er[:,1])-L/2-extent;cl=np.where(ss>=er[:,1],er[:,3]-vv,vv-er[:,3]);ts=ttc(gg,cl)
        allg.extend(gg[act]);allt.extend(ts[act&np.isfinite(ts)])
        coll |= rectangle_overlap(er[:,1],er[:,2],er[:,5],ss,dd)
    jr=np.diff(er[:,4])/DT
    metric=dict(scenario=scenario,seed=seed,method=method,g_min=min(allg,default=np.nan),ttc_min=min(allt,default=np.nan),rear_a_min=float(re[:,2].min()),jerk_rms=float(np.sqrt(np.mean(jr**2))),a_abs_max=float(np.abs(er[:,4]).max()),travel_time=travel,mean_speed=ROAD/travel if finished else np.nan,collision_samples=int(coll.sum()),fallback_cycles=fallbacks,lane_change_start=start if start is not None else '',completed=finished,initial_rear_speed=params['rv'],initial_rear_gap=params['gap'],initial_front_speed=params['fv'])
    return rows,candidates,metric

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=5);args=ap.parse_args()
    out=OUT/'data';out.mkdir(parents=True,exist_ok=True)
    (out/'experiment_config.json').write_text(json.dumps(CONFIG,ensure_ascii=False,indent=2),encoding='utf-8')
    metrics=[];allc=[];t0=time.time()
    cases=[('base',0,dict(rv=22.,gap=25.,fv=15.))]
    for sc,rv_range,gap_range in [('S1',(18,21),(35,45)),('S2',(23,27),(35,45)),('S3',(18,21),(18,25)),('S4',(23,27),(18,25))]:
        for seed in range(args.seeds):
            rg=np.random.default_rng(seed+100)
            cases.append((sc,seed,dict(rv=rg.uniform(*rv_range),gap=rg.uniform(*gap_range),fv=rg.uniform(14,17))))
    for sc,seed,p in cases:
        for method in ['M1','M2','M3']:
            rows,cs,ms=run(sc,seed,method,p);metrics.append(ms);allc.extend(cs)
            write_csv(out/f'trajectory_{sc}_{seed}_{method}.csv',rows)
            print(sc,seed,method,'T=',round(ms['travel_time'],2),'jerk=',round(ms['jerk_rms'],3),'col=',ms['collision_samples'],'start=',ms['lane_change_start'],flush=True)
    write_csv(out/'run_metrics.csv',metrics);write_csv(out/'candidates.csv',allc)
    (out/'provenance.json').write_text(json.dumps({'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'runs':len(metrics),'seeds_per_scenario':args.seeds,'elapsed_seconds':time.time()-t0},indent=2),encoding='utf-8')
    print('DONE',time.time()-t0,flush=True)

if __name__=='__main__':main()

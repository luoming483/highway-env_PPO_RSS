"""Unmodified Chapter2 planner -> physical commands -> native highway-env dynamics."""
import sys,time,csv
from pathlib import Path
import numpy as np
import gymnasium as gym
from highway_env.envs.highway_env import HighwayEnv
from highway_env.road.road import Road,RoadNetwork
from highway_env.road.lane import StraightLane
from highway_env.vehicle.kinematics import Vehicle
from settings import CONFIG,OUT
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'chapter2_experiment'))
import simulate as base
W0=np.array(CONFIG['base_weights'])

class PhysicalWorld(HighwayEnv):
 def _create_road(self):
  net=RoadNetwork()
  for d in [1.75,5.25]:net.add_lane('a','b',StraightLane([-200,d],[2000,d],width=3.5,speed_limit=35))
  self.road=Road(net,np_random=self.np_random)
 def _create_vehicles(self):
  p=self.params
  vehicles=[Vehicle(self.road,[x,d],0,v) for x,d,v in [(0,1.75,20),(-p['gap']-base.L,5.25,p['rv']),(85,5.25,25),(45,1.75,p['fv'])]]
  for v in vehicles:v.LENGTH=base.L;v.WIDTH=base.W
  self.road.vehicles=vehicles;self.controlled_vehicles=[vehicles[0]]

def scenario_parameters(name,seed):
 r=np.random.default_rng(seed+100);c=CONFIG['scenarios'][name]
 return dict(rv=r.uniform(*c['rv']),gap=r.uniform(*c['gap']),fv=r.uniform(*CONFIG['front_speed_range']))

def vx(v):
 beta=np.arctan(.5*np.tan(v.action['steering']))
 return float(v.speed*np.cos(v.heading+beta))

class WeightEnv(gym.Env):
 def __init__(self,train_seed=0,rank=0,ablation=False,training=True,log_path=None):
  self.train_seed=train_seed;self.rank=rank;self.training=training;self.ablation=ablation
  self.rng=np.random.default_rng(train_seed*100+rank);self.episode=0;self.worker_steps=0
  self.action_space=gym.spaces.Box(-1.,1.,(3,),dtype=np.float32);self.observation_space=gym.spaces.Box(-2.,2.,(11,),dtype=np.float32)
  self.world=None;self.log_path=log_path;self.handle=None;self.writer=None
 def reset(self,seed=None,options=None):
  super().reset(seed=seed)
  if options:self.scenario=options['scenario'];self.case_seed=options['case_seed']
  else:self.scenario=self.rng.choice(list(CONFIG['scenarios']));self.case_seed=10000+self.train_seed*1000000+self.rank*100000+self.episode
  self.params=scenario_parameters(self.scenario,self.case_seed);self.episode+=1;self.plan_rng=np.random.default_rng(self.case_seed+1000)
  if self.world is None:
   # HighwayEnv constructor resets immediately; provide deterministic scenario before construction.
   class ScenarioWorld(PhysicalWorld):params=self.params
   self.world=ScenarioWorld(config=dict(vehicles_count=0,lanes_count=2,simulation_frequency=20,policy_frequency=1,duration=30,offscreen_rendering=True))
  self.world.params=self.params;self.world.reset(seed=self.case_seed)
  self.ev,self.rv,self.fv,self.cv=self.world.road.vehicles
  self.locked=None;self.start=None;self.block=0;self.last_weights=W0.copy();self.last_a=0.;self.rear_a=0.;self.total_reward=0.
  self.samples=[];self.cycle_records=[];self.times=[];self.qp_failed=0;self.total_bad=0;self.terminated_reason='';self.travel=np.nan;self.now=0.
  return self.observe(),{}
 def safety(self):
  e=self.ev;gmin=np.inf;tmin=np.inf;coll=False
  ex=(base.L*abs(np.cos(e.heading))+base.W*abs(np.sin(e.heading)))/2
  ey=(base.L*abs(np.sin(e.heading))+base.W*abs(np.cos(e.heading)))/2
  for other in [self.rv,self.fv,self.cv]:
   if abs(e.position[1]-other.position[1])<ey+base.W/2:
    g=abs(other.position[0]-e.position[0])-ex-base.L/2
    closing=(vx(e)-vx(other)) if other.position[0]>=e.position[0] else (vx(other)-vx(e))
    gmin=min(gmin,g)
    if g>0 and closing>1e-8:tmin=min(tmin,g/closing)
   coll|=bool(base.rectangle_overlap(*e.position,e.heading,*other.position))
  return gmin,tmin,bool(coll or e.crashed)
 def observe(self):
  _,tt,_=self.safety();v=vx(self.ev)
  front=self.fv if self.ev.position[1]>3.5 else self.cv
  phase=0 if self.start is None or self.now<self.start else (1 if self.now<self.start+3 else 2)
  values=[v/35,self.last_a/4,np.clip((25-v)/20,-1,1),np.clip((front.position[0]-self.ev.position[0]-base.L)/100,0,1),
   np.clip((self.ev.position[0]-self.rv.position[0]-base.L)/100,0,1),np.clip((vx(self.rv)-v)/10,-1,1),min(tt,10)/10,phase/2,*list(self.last_weights/W0)]
  return np.clip(np.array(values,dtype=np.float32),-2,2)
 def step(self,action):return self.advance(action)
 def advance(self,action,fixed_weights=None):
  obs=self.observe();action=np.clip(np.asarray(action,float),-1,1)
  if self.ablation:action=np.zeros(3)
  weights=np.clip(W0*np.exp(.5*action),.5*W0,2*W0) if fixed_weights is None else np.array(fixed_weights)
  ego=np.array([self.ev.position[0],vx(self.ev),self.last_a]);rear=np.array([self.rv.position[0],vx(self.rv),self.rear_a])
  front=[self.fv.position[0],vx(self.fv)];current=[self.cv.position[0],vx(self.cv)]
  token=base.EGO_WEIGHTS.set(tuple(weights));t0=time.perf_counter()
  try:best,scored=base.plan(ego,rear,front,current,self.now,'M1',self.plan_rng,self.locked)
  finally:base.EGO_WEIGHTS.reset(token)
  solve_ms=(time.perf_counter()-t0)*1000;self.times.append(solve_ms);self.qp_failed+=sum(r['reason']=='constraint_failed' for r in scored)
  if best is None:
   self.total_bad+=1
   es,ev,ea=base.motion(ego[0],ego[1],[max(-ego[1],-3.,ego[2]-.8),0.])
   d,dd=base.lateral(self.now,self.locked[1] if self.locked else None,self.locked[2] if self.locked else 1.75)
  else:
   es,ev,ea,d,dd=[best[k] for k in ['es','ev','ea','ed','dd']]
   if best['maneuver']!='KEEP' and self.locked is None:self.locked=(best['maneuver'],best['t_s'],best['target']);self.start=best['t_s']
  (_,_,ra),_=base.ga(rear,es,ev,d,np.random.default_rng(self.case_seed*100+self.block+77))
  rows=[];ended=False;collision=False;cycle_start=self.now
  for k in range(5):
   oldv=vx(self.ev);oldrv=vx(self.rv);oldx=self.ev.position[0]
   for sub in range(4):
    t=(k*.2+sub*.05);preview=min(t+.2,8.)
    desired_d=np.interp(preview,base.T,d);desired_dv=np.interp(preview,base.T,dd)
    lateral_v=desired_dv+2.*(desired_d-self.ev.position[1])
    desired_heading=np.arcsin(np.clip(lateral_v/max(self.ev.speed,1.),-.7,.7))
    heading_rate=5.*((desired_heading-self.ev.heading+np.pi)%(2*np.pi)-np.pi)
    slip=np.arcsin(np.clip(base.L/2/max(self.ev.speed,1.)*heading_rate,-.8,.8))
    steering=float(np.clip(np.arctan(2*np.tan(slip)),-.4,.4))
    accel=float(np.clip(ea[k]+(np.interp(t,base.T,ev)-vx(self.ev)),-3,2))
    self.ev.act(dict(acceleration=accel,steering=steering));self.rv.act(dict(acceleration=float(ra[k]),steering=0.))
    self.fv.act(dict(acceleration=0.,steering=0.));self.cv.act(dict(acceleration=0.,steering=0.))
    self.world.road.act();self.world.road.step(.05)
   self.now=cycle_start+(k+1)*.2
   v=vx(self.ev);a=(v-oldv)/.2;j=(a-self.last_a)/.2;self.last_a=a;self.rear_a=(vx(self.rv)-oldrv)/.2
   gap,tt,col=self.safety();collision|=col
   if self.ev.position[0]>=200 and not collision:
    self.travel=self.now-.2+.2*(200-oldx)/(self.ev.position[0]-oldx)
   row=dict(t=self.now,s=float(self.ev.position[0]),d=float(self.ev.position[1]),v=v,a=a,j=j,
    rear_s=float(self.rv.position[0]),rear_v=vx(self.rv),rear_a=self.rear_a,gap=gap,ttc=tt,collision=int(col),
    planned_d=float(d[k+1]),lateral_error=float(self.ev.position[1]-d[k+1]),heading=float(self.ev.heading))
   self.samples.append(row);rows.append(row)
   if collision or np.isfinite(self.travel):ended=True;break
  arr=lambda key:np.array([r[key] for r in rows]);v=arr('v');a=arr('a');j=arr('j');tt=arr('ttc');gap=arr('gap')
  terms=[-float(np.mean(((25-v)/25)**2)),-.1*float(np.mean((a/3)**2)),-.2*float(np.mean((j/3)**2)),
   -5*float(np.mean(np.maximum(0,3-tt)**2+np.maximum(0,5-gap)**2)),-.05*float(action@action)]
  reward=sum(terms);self.total_reward+=reward
  record=dict(step=self.worker_steps,seed=self.train_seed,scenario=self.scenario,method='L',episode=self.episode,case_seed=self.case_seed,t=cycle_start,
   **{f'state[{i}]':float(x) for i,x in enumerate(obs)},**{f'action[{i}]':float(x) for i,x in enumerate(action)},w_v=weights[0],w_a=weights[1],w_j=weights[2],reward=reward,
   **dict(zip(['reward_speed','reward_accel','reward_jerk','reward_safe','reward_action'],terms)),e_v=float(np.sqrt(np.mean((25-v)**2))),a=float(a.mean()),j=float(np.sqrt(np.mean(j*j))),
   ttc=float(tt.min()),gap=float(gap.min()),collision=int(collision),qp_status='ok' if best else 'no_feasible_candidate',solve_time_ms=solve_ms)
  self.cycle_records.append(record)
  if self.log_path:
   if self.handle is None:
    self.handle=Path(self.log_path).open('w',encoding='utf-8-sig',newline='');self.writer=csv.DictWriter(self.handle,fieldnames=record.keys());self.writer.writeheader()
   self.writer.writerow(record)
  self.block+=1;self.worker_steps+=1;self.last_weights=weights
  truncated=self.now>=30-1e-8 and not ended;info={'record':record}
  if ended or truncated:
   self.terminated_reason='collision' if collision else ('distance' if np.isfinite(self.travel) else 'time_limit')
   info['episode_summary']=self.metrics()
   if self.handle:self.handle.flush()
  return self.observe(),reward,ended,truncated,info
 def metrics(self):
  ar=lambda k:np.array([r[k] for r in self.samples]);v=ar('v');a=ar('a');j=np.diff(a)/.2
  return dict(scenario=self.scenario,case_seed=self.case_seed,episode_return=self.total_reward,episode_len=self.block,e_v_rms=float(np.sqrt(np.mean((25-v)**2))),
   jerk_rms=float(np.sqrt(np.mean(j*j))) if len(j) else 0.,a_peak=float(np.abs(a).max()),mean_speed=float(v.mean()),travel_time=float(self.travel),
   min_ttc=float(ar('ttc').min()),min_gap=float(ar('gap').min()),collisions=int(ar('collision').sum()),completed=bool(np.isfinite(self.travel)),termination=self.terminated_reason,
   fallback_cycles=self.total_bad,qp_failed_candidates=self.qp_failed,solve_mean_ms=float(np.mean(self.times)),solve_p95_ms=float(np.quantile(self.times,.95)),solve_max_ms=float(np.max(self.times)),
   lateral_error_rms=float(np.sqrt(np.mean(ar('lateral_error')**2))),lateral_error_max=float(np.abs(ar('lateral_error')).max()))
 def close(self):
  if self.handle:self.handle.close();self.handle=None
  if self.world:self.world.close();self.world=None

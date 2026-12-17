"""Isolated research treatments. No CARLA, data archives or frozen tables required."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.behavior import Belief
from simulation.planning.highway import OURS, PRIOR, initialize, run, warmup
from simulation.planning.model import Car, GAP, TTC, T, coast, audit
from simulation.planning.refinement import Refinement, temper
from simulation.planning.robustness import Trial
from simulation.planning.world import audit_inputs, measure
from tests.test_chapter3_highway_game import CAL
from tools.chapter3.run_experiment import cases
from tools.extension.validation import GUARD, DUAL, CONFIGS, confirmation, jobs
from tools.extension.style_check import validate


def example(seed, env, variant):
    start = 50000 + ((seed-50000)//40000)*40000
    case = next(c for c in cases(40, start) if c[1]==seed)
    experiment = Trial(seed, CONFIGS[env], case[2])
    return run(experiment.history(case[2:]),case[-1],OURS,CAL,experiment=experiment,refinement=variant)


class EstimatorTests(unittest.TestCase):
    def test_low_information_keeps_prior(self):
        prior,post = Belief(weights=(.4,.6,0.)),Belief(weights=(.96,.04,0.))
        self.assertEqual(temper(prior,post,[26.,26.],.3),prior)
        self.assertEqual(temper(prior,post,[26.,26.],0.),post)
        low = temper(prior,post,[26.,27.],.3)
        high = temper(prior,post,[26.,31.],.3)
        self.assertLess(prior.weights[0],low.weights[0])
        self.assertLess(low.weights[0],high.weights[0])
        self.assertEqual(high.weights[2],0.)

    def test_constant_history_and_scale_reach_planner(self):
        args=(29.,16.,18.,31.5,58.,.7)
        history = Trial(1, CONFIGS['linear'],29.).history(args)
        cfg = Refinement(evidence_floor=.30)
        for method in (OURS,PRIOR):
            game=initialize(history,method,CAL,refinement=cfg)
            self.assertEqual(game.model.belief,game.model.prior)
        from simulation.planning.response import follower
        commands=[]
        for k in (1.,.3):
            history=warmup(*args)
            game=initialize(history,OURS,CAL,refinement=Refinement(command_scale=k))
            with patch('simulation.planning.highway.follower',wraps=follower) as mock:
                game.plan(history[-1][1],0.)
                commands.append(mock.call_args_list[0].kwargs['command'])
        self.assertNotAlmostEqual(commands[0],0.)
        self.assertAlmostEqual(commands[0]*.3,commands[1])

    def test_holdout_labels_cannot_change_predictions(self):
        n=15
        data=pd.DataFrame(dict(video=np.repeat([1,2,3],5),assumed_length=4.8,
                               cv=25.,target=np.arange(n)+21.,accel=.5,lead_speed=27.,
                               gap=np.arange(n)+10.,inferred_headway=np.arange(n)*.1,
                               posterior=24.,prior=23.,tempered=24.5))
        a=validate(data)
        data.loc[data.video==1,'target']=0.
        b=validate(data)
        cols=['local','local_style','adjusted_tempered','adjusted_prior','adjusted_posterior']
        pd.testing.assert_frame_equal(a.loc[a.video==1,cols],b.loc[b.video==1,cols])


class PlanningReserveTests(unittest.TestCase):
    def test_random_feasibility_margins(self):
        for values in [dict(uncertainty=-1.),dict(command_scale=1.1),dict(passing=True),
                       dict(evidence_floor=float('nan'))]:
            with self.assertRaises(ValueError):
                Refinement(**values)
        rng=np.random.default_rng(123)
        for _ in range(200):
            car=Car(rng.normal()*50,rng.uniform(0,35))
            base=coast(car)
            for bound in (DUAL.leader(car),DUAL.passed_vehicle(base)):
                self.assertEqual(bound.x[0],car.s)
                np.testing.assert_array_equal(base.v,bound.v)
                self.assertTrue((bound.x <= base.x).all())
                self.assertTrue(np.all(np.diff(base.x-bound.x)>=-1e-8))
            self.assertIs(GUARD.passed_vehicle(base),base)
            self.assertEqual(len(T),len(base.x))

    def test_current_front_ttc(self):
        original,rows=example(80027,'filtered_delay',None)
        ego,box,neighbours=audit_inputs(rows,20)
        self.assertLess(audit(ego,box,[neighbours[2]]).ttc,TTC)
        candidate,rows=example(80027,'filtered_delay',GUARD)
        self.assertEqual(candidate['status'],'finished')
        self.assertTrue(measure(rows,20).safe)

    def test_target_lane_car_after_pass(self):
        _,rows=example(150003,'filtered_delay',GUARD)
        ego,box,neighbours=audit_inputs(rows,20)
        self.assertLess(audit(ego,box,[neighbours[0]]).gap,GAP)
        candidate,rows=example(150003,'filtered_delay',DUAL)
        self.assertEqual(candidate['status'],'finished')
        self.assertTrue(measure(rows,20).safe)

    def test_leader_event_and_nominal_invariance(self):
        trial=Trial(3,CONFIGS['lead_brake'],29.)
        self.assertEqual([trial.current_action(t) for t in (1.45,1.5,2.45,2.5)],[0.,-1.,-1.,0.])
        _,rows=example(150003,'lead_brake',DUAL)
        self.assertAlmostEqual(rows[0][12]-rows[50][12],1.)
        for seed in (50001,60002,70003,80004):
            a,ref=example(seed,'reference',None)
            b,actual=example(seed,'reference',Refinement())
            self.assertEqual(a,b)
            np.testing.assert_array_equal(ref,actual)

    def test_seeds_do_not_overlap(self):
        first={c[1] for c,_,_ in jobs('holdout',1.,40)}
        second={c[1] for c,_,_ in jobs('confirmation',1.,40)}
        self.assertFalse(first & second)
        self.assertEqual(len(first|second),320)
        arms=list(confirmation())
        self.assertEqual(len(arms),len(set(arms)))

    def test_abort_is_logged_without_changing_controls(self):
        case = next(c for c in cases(40,170000) if c[1]==200014)
        def replay(events):
            trial = Trial(case[1],CONFIGS['noise'],case[2])
            return run(trial.history(case[2:]),case[-1],OURS,CAL,experiment=trial,
                       refinement=DUAL,events=events)
        events=[]
        result,rows = replay(events)
        self.assertEqual((result,rows),replay(None))
        self.assertEqual(result['status'],'no_verified_path')
        self.assertTrue(events[-1]['abort'])
        self.assertFalse(events[-1]['path_verified'])
        self.assertEqual(events[-1]['t'],rows[-1][0])

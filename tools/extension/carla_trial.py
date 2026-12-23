"""Live Chapter 3 controller on a private, disposable CARLA instance."""
import argparse
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from adapters.carla_low import Fleet, LANES, Road, TownRoad
from simulation.planning.calibrated import calibration
from simulation.planning.highway import OURS, PRIOR, run, warmup
from simulation.planning.model import DT, HOME, TARGET, Scene
from simulation.planning.world import FIELDS, measure
from simulation.planning.robustness import Trial, CONDITIONS
from tools.extension.validation import GUARD, DUAL
from tools.chapter3.run_experiment import cases

ROOT = Path(__file__).resolve().parents[2]
LOG = ('frame', 't', 'a_cmd', 'rear_cmd', 'throttle', 'brake', 'steer', 'ref_y',
       'y', 'ref_speed', 'speed', 'yaw', 'rear_y', 'front_y', 'current_y')


def connect(carla, port):
    client = carla.Client('127.0.0.1', port)
    client.set_timeout(4.)
    deadline = time.monotonic()+150
    while True:
        try:
            version = client.get_server_version()
            break
        except RuntimeError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)
    if version != client.get_client_version():
        raise RuntimeError(f"Incompatible client and server: {client.get_client_version()}, {version}")
    client.set_timeout(90.)
    print('Connected', version, client.get_world().get_map().name, flush=True)
    return client


def straight(carla, client):
    road = Path(__file__).with_name('straight.xodr').read_text(encoding='utf8')
    params = carla.OpendriveGenerationParameters(vertex_distance=2., max_road_length=50.,
             wall_height=.5, additional_width=.6, smooth_junctions=False, enable_mesh_visibility=True)
    world = client.generate_opendrive_world(road, params)
    road_map = world.get_map()
    for lane, y in ((-2, HOME), (-1, TARGET)):
        x, cy = Road().coordinates(0., y)
        pos = road_map.get_waypoint_xodr(1, lane, x).transform.location
        np.testing.assert_allclose([pos.x, pos.y], [x, cy], atol=1.e-3)
    return world, Road()


def town04(carla, client):
    world = client.load_world('Town04_Opt')
    world.set_weather(carla.WeatherParameters.ClearNoon)
    return world, TownRoad(world.get_map())


def configure(world, rgb):
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.substepping = True
    settings.max_substep_delta_time = .01
    settings.max_substeps = 5
    settings.no_rendering_mode = not rgb
    world.apply_settings(settings)
    world.tick()
    print('Road ready', world.get_settings(), flush=True)


def evaluate(carla, world, road, case, method, out, rgb, variant=None, *,
             cost_policy=None, plan_log=None, events=None):
    seed = case[1]
    name = f'{seed}_{method}'
    experiment = None
    if variant:
        name += '_'+variant
        experiment = Trial(seed, CONDITIONS['filtered_delay'], case[2])
    history = warmup(*case[2:])
    initial = history[-1][1]
    fleet = Fleet(carla, world, road)
    try:
        scene = fleet.start(initial, out/(name+'.mp4') if rgb else None)
        # A velocity initialization impulse is not a physical observation of acceleration.
        scene = Scene(*(car._replace(a=ref.a) for car, ref in zip(scene, initial)))
        fleet.initial_row = (0., *scene.ego, *fleet.initial_row[4:6], *scene.adjacent, *fleet.initial_row[9:])
        history[-1] = (0., scene)
        print('Initial state', name, scene, flush=True)
        t0 = time.perf_counter()
        result, rows = run(history, case[-1], method, calibration(), plant=fleet,
                           experiment=experiment, refinement={'guard':GUARD,'dual':DUAL}.get(variant),
                           cost_policy=cost_policy, plan_log=plan_log, events=events)
        elapsed = time.perf_counter()-t0
        # Flush pending collision events after the final logged tick.
        fleet.flush()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        fleet.close()
    log = pd.DataFrame(fleet.log, columns=LOG)
    log.to_csv(out/(name+'_control.csv'), index=False)
    pd.DataFrame(rows, columns=FIELDS).to_csv(out/(name+'.csv'), index=False)
    check = measure(rows, subdivisions=20)
    contacts = sum(frame <= fleet.frame for frame in fleet.contacts)
    return dict(seed=seed, method=method, variant=variant, status=result['status'], completed=result['completed'],
                safe_finish=result['status']=='finished' and check.safe and not contacts,
                order=result['order'], aborts=result['aborts'], duration=result['time'],
                speed=result['speed'], jerk=result['jerk'], gap=check.gap, ttc=check.ttc, collision=check.collision,
                sensor_contact_frames=contacts, ticks=len(log), rgb_frames=fleet.frames,
                wall_seconds=elapsed, ticks_per_second=len(log)/elapsed,
                rms_y=np.sqrt(np.mean((log.y-log.ref_y)**2)), max_y=(log.y-log.ref_y).abs().max(),
                rms_speed=np.sqrt(np.mean((log.speed-log.ref_speed)**2)),
                end_error=abs(TARGET-rows[-1][4]),
                max_neighbor_offset=log[['rear_y','front_y','current_y']].sub(list(LANES[1:]), axis=1).abs().max().max(),
                x0_max=max(abs(a.s-b.s) for a,b in zip(scene,initial)),
                v0_max=max(abs(a.v-b.v) for a,b in zip(scene,initial)))


def main():
    import faulthandler
    import carla
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-port', type=int, required=True,
                        help='Dedicated local server only. Its world will be replaced.')
    parser.add_argument('--no-rgb', action='store_true')
    parser.add_argument('--town04', action='store_true')
    parser.add_argument('--stress', action='store_true', help='Same posterior and filtered noisy measurements, with 200 ms longitudinal delay')
    parser.add_argument('--seeds', type=int, nargs='+', default=[60002])
    args = parser.parse_args()
    available = {c[1]: c for start in (50000,90000,130000,170000) for c in cases(40,start)}
    jobs = [available[seed] for seed in args.seeds]
    rgb = not args.no_rgb
    out = ROOT/'runs/extension/carla'/(('town04_' if args.town04 else '')+('rgb' if rgb else 'physics'))
    if args.stress:
        out = ROOT/'runs/robust_v2/carla/comparison'/out.name
    out.mkdir(parents=True, exist_ok=True)
    client = connect(carla, args.private_port)
    world, road = town04(carla, client) if args.town04 else straight(carla, client)
    configure(world, rgb)
    client.set_timeout(12.)
    results = []
    arms = ([(OURS,v) for v in ('original','guard','dual')] if args.stress
            else [(OURS,None), (PRIOR,None)])
    for job in jobs:
        for method, variant in arms:
            faulthandler.dump_traceback_later(35, repeat=True)
            results.append(evaluate(carla, world, road, job, method, out, rgb, variant))
            pd.DataFrame(results).to_csv(out/'summary.csv', index=False)
            print(results[-1], flush=True)
    faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    main()

"""Optional CARLA plant. The game and FSM alone choose the maneuver and reference."""
import math
from queue import Queue, Empty
from dataclasses import dataclass
import subprocess

import numpy as np

from simulation.planning.model import HOME, TARGET, DT, Car, Scene

ROLL = 80
LANES = HOME, TARGET, TARGET, HOME
WIDTH, HEIGHT = 960, 540


@dataclass(frozen=True)
class Road:
    x: float = 220.
    y: float = TARGET
    heading: float = 0.
    roll: int = ROLL

    def coordinates(self, s, y):
        """Chapter 3 positive-left -> CARLA positive-right."""
        c, h = math.cos(self.heading), math.sin(self.heading)
        return self.x+s*c+(y-HOME)*h, self.y+s*h-(y-HOME)*c

    def project(self, x, y):
        c, h = math.cos(self.heading), math.sin(self.heading)
        return c*x+h*y, h*x-c*y

    def locate(self, p):
        return (*self.project(p.x-self.x,p.y-self.y), self)

    def spawn(self, s, lane):
        return (*self.coordinates(s,lane), 0., self.heading)


class TownRoad:
    """Road-aligned coordinates on Town04's westbound highway. Use its measured grade."""
    roll = 56

    def __init__(self, road_map):
        start = road_map.get_waypoint_xodr(38, -3, 33.)
        points = []
        for d in range(10, 671, 2):
            w, = start.next(float(d))
            loc = w.transform.location
            if abs(w.lane_width-3.5) > .02 or abs(w.get_left_lane().lane_width-3.5) > .02:
                raise ValueError('Town04 lane geometry changed')
            points.append((loc.x, loc.y, loc.z))
        self.points = np.asarray(points)
        delta = np.diff(self.points[:,:2], axis=0)
        self.s = np.r_[0., np.cumsum(np.linalg.norm(delta,axis=1))]
        self.s -= self.s[75]
        self.headings = np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        if not np.all(delta[:,0] < 0):
            raise ValueError('Expected westbound highway')

    def locate(self, p):
        i = int(np.clip(np.searchsorted(-self.points[:,0],-p.x)-1,0,len(self.headings)-1))
        x,y,_ = self.points[i]
        segment = Road(x,y,self.headings[i])
        ds,d = segment.project(p.x-x,p.y-y)
        s = self.s[i]+ds
        if not self.s[0] <= s <= self.s[-1]:
            raise RuntimeError('Outside measured Town04 segment')
        return s,d,segment

    def spawn(self, s, lane):
        i = np.searchsorted(self.s, s)-1
        if not 0 <= i < len(self.headings):
            raise ValueError('Spawn outside measured Town04 segment')
        x,y,_ = self.points[i]
        segment = Road(x,y,self.headings[i])
        z = np.interp(s,self.s,self.points[:,2])
        return (*segment.coordinates(s-self.s[i],lane), z, segment.heading)


def read_state(actor, road=Road()):
    p = actor.get_transform()
    vel = actor.get_velocity()
    acc = actor.get_acceleration()
    s, d, segment = road.locate(p.location)
    v, dy = segment.project(vel.x, vel.y)
    angle = segment.heading-math.radians(p.rotation.yaw)
    return (Car(s, v, segment.project(acc.x, acc.y)[0]),
            HOME+d, dy, math.atan2(math.sin(angle), math.cos(angle)))


def clip(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class Servo:
    """Velocity feedback and small-angle lane tracking for a straight road."""
    speed: float
    trim: float = .65
    integral: float = 0.

    def command(self, pose, acceleration, target):
        car, y, _, yaw = pose
        error = self.speed-car.v
        self.integral = clip(self.integral + DT*error, -1., 1.)
        self.speed = clip(self.speed + DT*acceleration, 0., 35.)
        demand = self.trim + (acceleration + 3.5*error + 1.2*self.integral)/15.
        throttle, brake = clip(demand, 0., 1.), clip(-demand, 0., 1.)
        ref_y, ref_dy, ref_ay = target
        v = max(5., car.v)
        heading = math.atan2(ref_dy, v)
        wheel = 2.8*ref_ay/v**2 + .9*(heading-yaw) + math.atan2(1.8*(ref_y-y), v)
        return throttle, brake, clip(-wheel/.55, -1., 1.)


class Fleet:
    """Four physical cars, one synchronous tick per control interval, optional RGB."""
    center_tolerance = .20

    def __init__(self, carla, world, road=Road()):
        self.api, self.world = carla, world
        self.road = road
        self.vehicles, self.log, self.contacts = [], [], []
        self.sensors = []
        self.encoder = None
        self.frames = 0
        self.images = Queue()

    def attach(self, name, transform, callback, **attributes):
        bp = self.world.get_blueprint_library().find(name)
        for key, value in attributes.items():
            bp.set_attribute(key, str(value))
        sensor = self.world.spawn_actor(bp, transform, attach_to=self.vehicles[0])
        self.sensors.append(sensor)
        sensor.listen(callback)

    def start(self, initial, output=None):
        api = self.api
        colors = ['190,18,28', '13,62,144', '230,230,230', '60,65,70']
        bp = self.world.get_blueprint_library().find('vehicle.tesla.model3')
        for car, lane, color in zip(initial, LANES, colors):
            bp.set_attribute('color', color)
            x, y, z, heading = self.road.spawn(car.s-car.v*DT*self.road.roll, lane)
            tf = api.Transform(api.Location(x=x, y=y, z=z+.45), api.Rotation(yaw=math.degrees(heading)))
            vehicle = self.world.spawn_actor(bp, tf)
            self.vehicles.append(vehicle)
            vehicle.apply_control(api.VehicleControl(brake=1.))
        for _ in range(20):
            self.world.tick()
        # Spin wheels up and let the automatic gearbox settle before scoring.
        # Velocity initialization is disabled for the entire measured episode.
        self.trims = [.65]*len(initial)
        for step in range(self.road.roll-6):
            self.stage(initial, step)
        self.attach('sensor.other.collision', api.Transform(), lambda e: self.contacts.append(e.frame))
        if output:
            self.attach('sensor.camera.rgb', api.Transform(api.Location(x=-32., y=-1., z=11.),
                        api.Rotation(pitch=-24.)), self.images.put, image_size_x=WIDTH,
                        image_size_y=HEIGHT, fov=84)
            self.encoder = subprocess.Popen([
                'ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgra',
                '-s', f'{WIDTH}x{HEIGHT}', '-r', str(round(1/DT)), '-i', 'pipe:0',
                '-an', '-c:v', 'libx264', '-crf', '17', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(output)], stdin=subprocess.PIPE)
        for step in range(self.road.roll-6, self.road.roll):
            self.frame = self.stage(initial, step)
        self.servos = [Servo(c.v, trim) for c, trim in zip(initial,self.trims)]
        print('Rolling throttle', self.trims, [a.get_control().gear for a in self.vehicles], flush=True)
        self.expected = self.frame
        self.record_frame()
        scene, self.initial_row = self.observe(0.)
        return scene

    def stage(self, initial, step):
        for i, (car, actor) in enumerate(zip(initial, self.vehicles)):
            p = actor.get_location()
            s, _, segment = self.road.locate(p)
            error = car.s - (self.road.roll-step)*DT*car.v - s
            actor.apply_control(self.api.VehicleControl(throttle=self.trims[i]))
            velocity = car.v+clip(6*error,-1.,1.)
            actor.set_target_velocity(self.api.Vector3D(x=velocity*math.cos(segment.heading),
                                                       y=velocity*math.sin(segment.heading)))
        frame = self.world.tick()
        # Estimate each car's steady accelerator position before handing off.
        if step >= 25:
            for i, (car, actor) in enumerate(zip(initial, self.vehicles)):
                v = actor.get_velocity()
                speed = self.road.locate(actor.get_location())[2].project(v.x,v.y)[0]
                self.trims[i] = clip(self.trims[i] + .25*(car.v-speed), .05,.95)
        return frame

    def record_frame(self, flush=False):
        if not self.encoder:
            return
        # GPU readback may trail the synchronous world by several frames.
        while self.expected <= self.frame:
            try:
                image = self.images.get(timeout=8. if flush else 0.)
            except Empty:
                if flush or self.frame-self.expected > 30:
                    raise RuntimeError("Camera stream stalled")
                return
            if image.frame < self.expected:
                continue
            if image.frame != self.expected:
                raise RuntimeError(f"Camera skipped frame {self.expected}")
            self.encoder.stdin.write(image.raw_data)
            self.frames += 1
            self.expected += 1

    def flush(self):
        for _ in range(5 if self.encoder else 1):
            self.world.tick()
        self.record_frame(flush=True)

    def observe(self, t):
        self.poses = [read_state(a, self.road) for a in self.vehicles]
        scene = Scene(*(pose[0] for pose in self.poses))
        e, r, f, c = scene
        _, y, dy, _ = self.poses[0]
        return scene, (t, *e, y, dy, *r, f.s, f.v, c.s, c.v)

    def step(self, t, acceleration, reaction, path):
        for i, (actor, pose, servo, a, lane) in enumerate(zip(
                self.vehicles, self.poses, self.servos, (acceleration, reaction, 0., 0.), LANES)):
            target = path.at(t) if i == 0 else (lane, 0., 0.)
            throttle, brake, steer = servo.command(pose, a, target)
            actor.apply_control(self.api.VehicleControl(throttle=float(throttle), brake=float(brake),
                                                        steer=float(steer)))
            if i == 0:
                command = (acceleration, reaction, throttle, brake, steer)
        frame = self.world.tick()
        if frame != self.frame+1:
            raise RuntimeError("Unexpected second synchronous client")
        self.frame = frame
        self.record_frame()
        scene, row = self.observe(t+DT)
        self.log.append((frame, t+DT, *command, path.at(t+DT)[0], row[4],
                         self.servos[0].speed, row[2], self.poses[0][3],
                         *(pose[1] for pose in self.poses[1:])))
        return scene, row

    def close(self):
        if self.encoder:
            self.encoder.stdin.close()
            if self.encoder.wait(timeout=30):
                raise RuntimeError("ffmpeg failed to save the CARLA RGB stream")
        for sensor in self.sensors:
            sensor.stop()
            if not sensor.destroy():
                raise RuntimeError("Sensor shutdown failed on the private server")
        for actor in self.vehicles:
            actor.destroy()

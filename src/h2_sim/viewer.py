"""Interactive/offscreen playback of the SAME delayed, noisy closed-loop plant.

This module must be imported after selecting MUJOCO_GL for headless rendering.
Visual reference bodies are fixed; only the seven right arm joints are driven.
"""
from collections import deque
from pathlib import Path
from contextlib import ExitStack
import json
import time
import numpy as np
import mujoco
from h2_control.controller import PrecisionController, describe_profile, load_config
from h2_accuracy.io_utils import sampling_window
from h2_control.experiment import STAGES, read_waypoints, schedule
from h2_control.model import ArmKinematics, ROOT
from h2_control.trajectory import plan_approach
from h2_sim.runtime import ArmSimulation, ArmSDKCommand, VISUAL_SCENE


def close_window(viewer):
    viewer.close()
    # close() requests an exit. Let the native thread release its model and
    # GL context before Python shuts down GLFW.
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            if viewer.m is None:
                return
        except mujoco.UnexpectedError:
            return
        time.sleep(.01)
    raise RuntimeError('MuJoCo 窗口关闭超时')


def plan_visits(points, stage, repeats):
    if stage == 'demo':
        return [(s, p, t) for s in ('rp', 'ap')
                for p, t in schedule(points[s], s, 1, include_initial=False)]
    stages=STAGES if stage=='all' else (stage,)
    return [(s,p,t) for s in stages for p,t in schedule(points[s],s,repeats)]


class Playback:
    def __init__(self, stage='demo', repeats=20, profile=None):
        for mesh in ('models/h2/meshes/torso_link.stl', 'models/wuji_hand2/vendor/meshes/right/r_wrist.STL'):
            if not (ROOT / mesh).is_file():
                raise FileNotFoundError('缺少官方网格，请运行 python3 scripts/tools/fetch_wuji_hand2.py')
        self.plant=ArmSimulation(VISUAL_SCENE, profile='perturbed')
        self.points=read_waypoints();self.arm=ArmKinematics();self.cfg=load_config(profile=profile)
        self.visits=plan_visits(self.points,stage,repeats)
        self.controller=PrecisionController(self.cfg['mode'],self.cfg,self.arm)
        self.plant.reset(self.points['initial_q_rad'])
        self.trace=deque(maxlen=450);self.index=-1;self.tick=0;self.elapsed=0.;self.finished=False
        self.period=1/self.cfg['control_hz']
        self.settle_s, self.window_s = sampling_window(self.cfg)
        self.control_ticks=round(self.period/self.plant.model.opt.timestep)
        if not np.isclose(self.control_ticks*self.plant.model.opt.timestep,self.period): raise ValueError('Invalid control period')
        self.hold_ticks = int(np.ceil((self.settle_s + self.window_s) / self.period - 1e-10)) * self.control_ticks
        self._next()

    def _next(self):
        self.index+=1
        if self.index==len(self.visits): self.finished=True;return
        stage,row,trial=self.visits[self.index]
        self.stage,self.row,self.trial=stage,row,trial
        # Match phase resets in the experiment runner.
        if self.index and stage!=self.visits[self.index-1][0]:
            self.plant.reset(self.points['initial_q_rad']);self.controller.reset();self.tick=0;self.trace.clear()
        self.goal=np.array(row['q_target_rad']);self.target=self.arm.fk(self.goal)[:3,3]
        start = (self.points['initial_q_rad'] if not self.index or stage != self.visits[self.index-1][0]
                 else self.visits[self.index-1][1]['q_target_rad'])
        self.path=plan_approach(start,self.goal,self.cfg)
        dt=self.plant.model.opt.timestep
        self.move_ticks=int(np.ceil(self.path.duration/dt/self.control_ticks))*self.control_ticks
        self.visit_tick=0;self.total_ticks=self.move_ticks+self.hold_ticks

    def advance(self, duration):
        dt=self.plant.model.opt.timestep
        for _ in range(max(1,round(duration/dt))):
            if self.finished: break
            cmd=None
            if self.tick%self.control_ticks==0:
                qd,vd,_=self.path.sample(min(self.visit_tick*dt,self.path.duration))
                cmd=self.controller.update(*self.plant.observe(),qd,vd,self.period)
                cmd=ArmSDKCommand(*cmd.as_tuple())
            self.plant.step(cmd);self.tick+=1;self.visit_tick+=1;self.elapsed+=dt
            if self.tick%30==0: self.trace.append(self.tcp.copy())
            if self.visit_tick>=self.total_ticks: self._next()
        # mj_step leaves Cartesian render transforms one integration step behind.
        mujoco.mj_forward(self.plant.model,self.plant.data)

    @property
    def tcp(self): return self.arm.fk(self.plant.data.qpos[self.plant.qids])[:3,3]
    @property
    def error_mm(self): return float(np.linalg.norm(self.tcp-self.target)*1000)
    def status(self):
        return f'{self.stage}/{self.row["point_id"]} trial={self.trial} progress={min(100,100*self.visit_tick/self.total_ticks):5.1f}% TCP={self.error_mm:8.3f} mm t={self.elapsed:.2f}s'


def camera():
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:]=[.17,-.14,.025];cam.distance=1.65;cam.azimuth=140;cam.elevation=-13
    return cam


def decorate(scene, playback, point_radius=.004):
    """Target spheres, live target, actual TCP and bounded trajectory."""
    def geom(kind,size,pos,rgba):
        if scene.ngeom>=scene.maxgeom: return None
        g=scene.geoms[scene.ngeom];scene.ngeom+=1
        mujoco.mjv_initGeom(g,kind,np.asarray(size,dtype=float),np.asarray(pos,dtype=float),np.eye(3).ravel(),np.asarray(rgba,dtype=np.float32))
        return g
    for stage,color in [('rp',[1,.56,.15,.85]),('calib',[.18,.72,1,.75]),('ap',[1,.27,.53,.85])]:
        for p in playback.points[stage]:
            geom(mujoco.mjtGeom.mjGEOM_SPHERE,[point_radius]*3,p['target_position_m'],color)
    geom(mujoco.mjtGeom.mjGEOM_SPHERE,[.008]*3,playback.target,[1,.2,.25,.65])
    geom(mujoco.mjtGeom.mjGEOM_SPHERE,[.004]*3,playback.tcp,[.1,1,1,1])
    pts=list(playback.trace)
    for a,b in zip(pts[:-1],pts[1:]):
        if np.linalg.norm(b-a)<1e-6: continue
        g=geom(mujoco.mjtGeom.mjGEOM_CAPSULE,[.001]*3,a,[.05,.7,.8,.8])
        if g is not None: mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.001,a,b)


def run(*,stage='demo',speed=1.,loop=False,record=None,snapshot=None,duration=None,fps=30,width=1600,height=1000,repeats=20,profile=None):
    if not np.isfinite(speed) or speed<=0: raise ValueError('speed must be positive')
    if duration is not None and (not np.isfinite(duration) or duration<=0): raise ValueError('duration must be positive')
    if min(fps,width,height,repeats)<=0: raise ValueError('fps, dimensions and repeats must be positive')
    if loop and (record or snapshot) and duration is None: raise ValueError('Loop recording requires --duration')
    playback = Playback(stage, repeats, profile)
    print(describe_profile(playback.cfg, playback.controller), flush=True)
    cam=camera();opt=mujoco.MjvOption();opt.geomgroup[3]=0
    started=time.perf_counter();last_print=-1.;frames=0;final_frame=None
    offscreen=bool(record or snapshot)
    if snapshot and duration is None: duration=8.
    with ExitStack() as stack:
        if offscreen:
            renderer=stack.enter_context(mujoco.Renderer(playback.plant.model,height=height,width=width))
            if record:
                import imageio.v2 as imageio
                Path(record).parent.mkdir(parents=True,exist_ok=True)
                writer=stack.enter_context(imageio.get_writer(str(record),fps=fps,codec='libx264',quality=8,macro_block_size=1))
        else:
            from mujoco import viewer as mjviewer
            viewer=mjviewer.launch_passive(playback.plant.model,playback.plant.data)
            stack.callback(close_window, viewer)
            with viewer.lock():
                viewer.cam.lookat[:]=cam.lookat;viewer.cam.distance=cam.distance;viewer.cam.azimuth=cam.azimuth;viewer.cam.elevation=cam.elevation
                viewer.opt.geomgroup[3]=0
        simulation_time=0.
        while True:
            if not offscreen and not viewer.is_running(): break
            if duration is not None and simulation_time>=duration-1e-9: break
            if playback.finished:
                if not loop: break
                # Keep model/data handles stable for the native passive viewer.
                playback.index=-1;playback.finished=False;playback.plant.reset(playback.points['initial_q_rad']);playback.controller.reset();playback.tick=0;playback.trace.clear();playback._next()
            target_time=(frames+1)*speed/fps
            if duration is not None: target_time=min(target_time,duration)
            step=target_time-simulation_time
            before=playback.elapsed;playback.advance(step);simulation_time+=playback.elapsed-before
            if record:
                renderer.update_scene(playback.plant.data,camera=cam,scene_option=opt);decorate(renderer.scene,playback)
                frame=renderer.render();final_frame=frame
                writer.append_data(frame)
            elif not offscreen:
                with viewer.lock():
                    viewer.user_scn.ngeom=0;decorate(viewer.user_scn,playback)
                viewer.sync()
                deadline=started+(frames+1)/fps
                if deadline>time.perf_counter(): time.sleep(deadline-time.perf_counter())
            frames+=1
            if simulation_time-last_print>=1:
                print(playback.status(),flush=True);last_print=simulation_time
        if snapshot:
            from PIL import Image
            if final_frame is None:
                renderer.update_scene(playback.plant.data,camera=cam,scene_option=opt)
                decorate(renderer.scene,playback)
                final_frame=renderer.render()
            Path(snapshot).parent.mkdir(parents=True,exist_ok=True);Image.fromarray(final_frame).save(snapshot)
    report=dict(stage=stage,frames=frames,simulation_seconds=simulation_time,wall_seconds=time.perf_counter()-started,
        tcp_error_mm=playback.error_mm,mujoco_warnings=[int(w.number) for w in playback.plant.data.warning],
        record=str(record) if record else None,snapshot=str(snapshot) if snapshot else None,width=width,height=height)
    if any(report['mujoco_warnings']): raise RuntimeError(report)
    print(json.dumps(report,indent=2));return report

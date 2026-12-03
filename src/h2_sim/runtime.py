"""MuJoCo plant and arm_sdk field-level motor model (no hardware transport).

Commands are delayed before motor PD evaluation, not after it. MuJoCo's dry
friction constraint provides actual stiction with a speed-dependent cap.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import yaml
import mujoco

ROOT = Path(__file__).resolve().parents[2]
TAU_MAX = np.array([130., 60., 60., 60., 60., 10., 10.])
SDK_INDICES = tuple(range(22,29))
JOINTS = tuple('right_'+n+'_joint' for n in
              ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw'))


def vector(value, name, nonnegative=False):
    a = np.broadcast_to(np.asarray(value, dtype=float), (7,)).copy()
    if not np.isfinite(a).all() or (nonnegative and np.any(a < 0)):
        raise ValueError(f'{name} must contain finite'+(' nonnegative' if nonnegative else '')+' values')
    return a


@dataclass
class ArmSDKCommand:
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray

    def validated(self):
        return ArmSDKCommand(*(vector(getattr(self,n), n, n in ('kp','kd'))
                               for n in ('q','dq','kp','kd','tau')))

    @classmethod
    def zero(cls):
        return cls(*(np.zeros(7) for _ in range(5)))


def motor_torque(command, q, dq):
    """tau = clip(kp*(q_des-q) + kd*(dq_des-dq) + tau_ff, +/-peak)."""
    c = command.validated()
    return np.clip(c.kp*(c.q-vector(q,'q')) + c.kd*(c.dq-vector(dq,'dq')) + c.tau,
                   -TAU_MAX, TAU_MAX)


class ArmSimulation:
    def __init__(self, model_path=ROOT/'sim/h2_right_arm_wuji2.xml', config=None):
        c = yaml.safe_load((ROOT/'config/sim_physics.yaml').read_text())
        if config is not None:
            c.update(yaml.safe_load(Path(config).read_text()) if isinstance(config,(str,Path)) else config)
        self.config = c
        self.model = m = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = d = mujoco.MjData(m)
        jids = [m.joint(n).id for n in JOINTS]
        self.qids = m.jnt_qposadr[jids]; self.dofs = m.jnt_dofadr[jids]
        self.actuators = np.array([m.actuator(n+'_motor').id for n in JOINTS])
        for name in ('timestep_s', 'stribeck_velocity_rad_s', 'hand_mass_scale','hand_inertia_scale'):
            if not np.isfinite(c[name]) or c[name] <= 0:
                raise ValueError(f'{name} must be positive')
        for name in ('command_delay_s','encoder_position_std_rad','encoder_velocity_std_rad_s'):
            if not np.isfinite(c[name]) or c[name] < 0:
                raise ValueError(f'{name} must be nonnegative')
        m.opt.timestep = c['timestep_s']
        ticks = c['command_delay_s']/c['timestep_s']
        if abs(ticks-round(ticks)) > 1e-9:
            raise ValueError('command_delay_s must be an integer multiple of timestep_s')
        self.delay_ticks = round(ticks)
        self.static = vector(c['coulomb_static'],'coulomb_static',True)
        self.dynamic = vector(c['coulomb_dynamic'],'coulomb_dynamic',True)
        if np.any(self.static < self.dynamic):
            raise ValueError('coulomb_static must be >= coulomb_dynamic')
        m.dof_damping[self.dofs] = vector(c['joint_damping'],'joint_damping',True)
        m.dof_armature[self.dofs] = vector(c['armature'],'armature',True)
        # MuJoCo dry-friction constraints are regularized: high impedance bounds creep.
        impedance = float(c['friction_solver_impedance'])
        if not np.isfinite(impedance) or not 0 < impedance < 1:
            raise ValueError('friction_solver_impedance must lie strictly between 0 and 1')
        m.dof_solimp[self.dofs, :2] = impedance
        m.dof_solref[self.dofs, 0] = 2*c['timestep_s']
        for i in range(1,m.nbody):
            name = m.body(i).name
            if name.startswith('r_'):
                m.body_mass[i] *= c['hand_mass_scale']
                m.body_inertia[i] *= c['hand_inertia_scale']
        mujoco.mj_setConst(m,d)
        self.rng = np.random.default_rng(c['seed'])
        self.queue = deque(); self.command = ArmSDKCommand.zero(); self.tick = 0
        mujoco.mj_forward(m,d)

    def reset(self, q=None):
        mujoco.mj_resetData(self.model,self.data)
        self.queue.clear(); self.command=ArmSDKCommand.zero(); self.tick=0
        self.rng = np.random.default_rng(self.config['seed'])
        if q is not None:
            self.data.qpos[self.qids] = vector(q,'q')
        mujoco.mj_forward(self.model,self.data)

    def observe(self):
        c,d = self.config,self.data
        return (d.qpos[self.qids] + self.rng.normal(0,c['encoder_position_std_rad'],7),
                d.qvel[self.dofs] + self.rng.normal(0,c['encoder_velocity_std_rad_s'],7))

    def step(self, command=None):
        if command is not None:
            self.queue.append((self.tick+self.delay_ticks,command.validated()))
        while self.queue and self.queue[0][0] <= self.tick:
            _,self.command = self.queue.popleft()
        q,dq = self.observe()
        tau = motor_torque(self.command,q,dq)
        self.data.ctrl[self.actuators] = tau
        v = self.data.qvel[self.dofs] / self.config['stribeck_velocity_rad_s']
        self.model.dof_frictionloss[self.dofs] = self.dynamic+(self.static-self.dynamic)*np.exp(-v*v)
        mujoco.mj_step(self.model,self.data)
        self.tick += 1
        if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):
            raise RuntimeError('MuJoCo produced a warning/nonfinite state')
        return tau.copy()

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
PHYSICS = ROOT / 'config/sim_physics.yaml'
SIM_SCENE = ROOT / 'models/assembled/h2_arm_sim.xml'
VISUAL_SCENE = ROOT / 'models/assembled/h2_arm_visual.xml'


def physics_config(config=None, profile='nominal'):
    settings = yaml.safe_load(PHYSICS.read_text())
    if config is not None:
        overrides = yaml.safe_load(Path(config).read_text()) if isinstance(config, (str, Path)) else config
        for section in ('nominal', 'perturbed'):
            settings[section].update(overrides.get(section, {}))
        settings.update({key: value for key, value in overrides.items() if key not in ('nominal', 'perturbed')})
    nominal = settings.pop('nominal')
    perturbed = settings.pop('perturbed')
    settings = {**nominal, **(perturbed if profile == 'perturbed' else {}), **settings}
    return settings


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
    def __init__(self, model_path=SIM_SCENE, config=None, *, profile='nominal'):
        if profile not in ('nominal', 'perturbed'):
            raise ValueError(f'Unknown physics profile: {profile}')
        c = physics_config(config, profile)
        self.config = c
        self.model = m = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = d = mujoco.MjData(m)
        jids = [m.joint(n).id for n in JOINTS]
        self.qids = m.jnt_qposadr[jids]; self.dofs = m.jnt_dofadr[jids]
        self.actuators = np.array([m.actuator(n+'_motor').id for n in JOINTS])
        for name in ('timestep_s', 'stribeck_velocity_rad_s', 'hand_mass_scale','hand_inertia_scale'):
            if not np.isfinite(c[name]) or c[name] <= 0:
                raise ValueError(f'{name} must be positive')
        c.setdefault('encoder_quantization_rad', 0.0)
        c.setdefault('static_disturbance_nm', [0.]*7)
        for name in ('command_delay_s','encoder_position_std_rad','encoder_velocity_std_rad_s','encoder_quantization_rad'):
            if not np.isfinite(c[name]) or c[name] < 0:
                raise ValueError(f'{name} must be nonnegative')
        m.opt.timestep = c['timestep_s']
        ticks = c['command_delay_s']/c['timestep_s']
        if abs(ticks-round(ticks)) > 1e-9:
            raise ValueError('command_delay_s must be an integer multiple of timestep_s')
        self.delay_ticks = round(ticks)
        self.noise_ticks = 1
        if 'motor_noise_hz' in c:
            rate = float(c['motor_noise_hz'])
            if not np.isfinite(rate) or rate <= 0:
                raise ValueError('motor_noise_hz must be positive')
            ticks = 1 / (rate * c['timestep_s'])
            if ticks < 1 or abs(ticks-round(ticks)) > 1e-9:
                raise ValueError('motor_noise_hz must divide the physics clock')
            self.noise_ticks = round(ticks)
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
        self.external_bias = vector(c['static_disturbance_nm'], 'static_disturbance_nm')
        self.external_amplitude = vector(c.get('external_disturbance_nm', [0]*7), 'external_disturbance_nm', True)
        self.external_frequency = float(c.get('external_disturbance_hz', .07))
        if not np.isfinite(self.external_frequency) or self.external_frequency < 0:
            raise ValueError('external_disturbance_hz must be nonnegative')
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

    def observe(self, *, rng=None):
        c,d = self.config,self.data
        rng = self.rng if rng is None else rng
        q = d.qpos[self.qids] + rng.normal(0,c['encoder_position_std_rad'],7)
        return self._quantize(q), d.qvel[self.dofs] + rng.normal(0,c['encoder_velocity_std_rad_s'],7)

    def _quantize(self, q):
        c = self.config
        step = c['encoder_quantization_rad']
        if step:
            q = np.round(q/step)*step
        return q

    def step(self, command=None):
        if command is not None:
            self.queue.append((self.tick+self.delay_ticks,command.validated()))
        while self.queue and self.queue[0][0] <= self.tick:
            _,self.command = self.queue.popleft()
        if self.noise_ticks == 1:
            q, dq = self.observe()
        else:
            if self.tick % self.noise_ticks == 0:
                self.q_noise = self.rng.normal(0, self.config['encoder_position_std_rad'], 7)
                self.dq_noise = self.rng.normal(0, self.config['encoder_velocity_std_rad_s'], 7)
            q = self._quantize(self.data.qpos[self.qids] + self.q_noise)
            dq = self.data.qvel[self.dofs] + self.dq_noise
        c = self.command
        tau = np.clip(c.kp*(c.q-q) + c.kd*(c.dq-dq) + c.tau, -TAU_MAX, TAU_MAX)
        self.data.ctrl[self.actuators] = tau
        v = self.data.qvel[self.dofs] / self.config['stribeck_velocity_rad_s']
        self.model.dof_frictionloss[self.dofs] = self.dynamic+(self.static-self.dynamic)*np.exp(-v*v)
        self.data.qfrc_applied[self.dofs] = self.external_bias + self.external_amplitude*np.sin(
            2*np.pi*self.external_frequency*self.data.time + np.arange(7))
        mujoco.mj_step(self.model,self.data)
        self.tick += 1
        if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):
            raise RuntimeError('MuJoCo produced a warning/nonfinite state')
        return tau.copy()

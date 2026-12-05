"""Hardware-free SDK, operator stop, and real telemetry integration tests."""

from contextlib import ExitStack, redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_experiment
from h2_accuracy.io_utils import sampling_window
from h2_control import diagnostics
from h2_control.controller import load_config
from h2_control.experiment import STAGES, read_waypoints
from h2_control.model import ArmKinematics, TAU_MAX
from h2_control.real import HELD_JOINTS, LEFT_HOLD_KD, LEFT_HOLD_KP, ArmFeedback, RealBackend, held_joint_names
from h2_control.real_session import (
    Confirmation, ImmediateRelease, Leg, RealLoop, StopRequest, checked_path,
    execute_real, new_run_directory, plan_return, real_geometry, stopping_path,
)
from h2_control.trajectory import plan_approach

MEASURED_HOME = np.deg2rad([7.76, -18.10, 12.72, 73., -1.40, .40, .46])
MEASURED_HELD = np.deg2rad([7.27, 17.94, -12.38, 73.44, .89, .28, -.93, 1.21, -.26])
LOW_SUPPORT_POSE = np.deg2rad([40., -25., 0., 95., 0., 0., 0.])


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class MockUnitree:
    def __init__(self, home, bias=None, *, held=None):
        self.home = np.array(home)
        self.q = self.home.copy()
        self.bias = np.zeros(7) if bias is None else np.array(bias)
        self.held = np.zeros(len(HELD_JOINTS)) if held is None else np.array(held)
        self.held_tau = dict.fromkeys(HELD_JOINTS, 0.)
        self.dq = np.zeros(7)
        self.tick = 0
        self.clock = 20.
        self.packets = []
        self.on_packet = lambda _: None
        self.update = True
        self.torque = np.full(7, .9)
        self.client = Mock()
        self.client.GetFsmId.return_value = (0, 703)
        self.client.EnableArmSDK.return_value = 0
        self.client.DisableArmSDK.return_value = 0
        self.sub = Mock()
        self.sub.Init.side_effect = self.subscribe
        self.publish = Mock()
        self.publish.Write.side_effect = self.write
        self.on_state = None
        self.interface = Mock()

    def subscribe(self, callback, depth):
        self.on_state = callback
        self.refresh()

    def refresh(self):
        if self.on_state is None or not self.update:
            return
        self.tick += 1
        motors = [SimpleNamespace(q=0., dq=0., tau_est=0.) for _ in range(35)]
        for i, motor in enumerate(motors[22:29]):
            motor.q, motor.dq, motor.tau_est = self.q[i], self.dq[i], self.torque[i]
        for index, q in zip(HELD_JOINTS, self.held):
            motors[index].q = q
            motors[index].tau_est = self.held_tau[index]
        self.on_state(SimpleNamespace(tick=self.tick, motor_state=motors))

    def write(self, command):
        self.last_motor_cmd = command.motor_cmd
        packet = SimpleNamespace(
            t=self.clock, weight=command.motor_cmd[31].q,
            measured_q=self.q.copy(), measured_dq=self.dq.copy(),
            q=np.array([m.q for m in command.motor_cmd[22:29]]),
            dq=np.array([m.dq for m in command.motor_cmd[22:29]]),
            tau=np.array([m.tau for m in command.motor_cmd[22:29]]),
            kp=np.array([m.kp for m in command.motor_cmd[22:29]]),
            kd=np.array([m.kd for m in command.motor_cmd[22:29]]),
        )
        self.packets.append(packet)
        self.q = packet.q + self.bias
        self.dq = packet.dq
        self.refresh()
        self.on_packet(packet)
        return True

    def monotonic(self):
        return self.clock

    def time(self):
        return 1_700_000_000. + self.clock

    def sleep(self, seconds):
        self.clock += seconds
        self.refresh()
        time.sleep(0)  # Let the watchdog and the return planner run.

    def install(self, stack):
        modules = {}

        def module(name, **attrs):
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                key = ".".join(parts[:i])
                modules.setdefault(key, ModuleType(key))
            vars(modules[name]).update(attrs)

        sdk = "unitree_sdk2py"
        module(sdk + ".core.channel", ChannelFactoryInitialize=self.interface,
               ChannelPublisher=Mock(return_value=self.publish), ChannelSubscriber=Mock(return_value=self.sub))
        module(sdk + ".idl.default", unitree_hg_msg_dds__LowCmd_=lambda: SimpleNamespace(
            motor_cmd=[SimpleNamespace() for _ in range(35)]))
        module(sdk + ".idl.unitree_hg.msg.dds_", LowCmd_=object, LowState_=object)
        module(sdk + ".h2.loco.h2_loco_client", LocoClient=lambda: self.client)
        module(sdk + ".utils.crc", CRC=lambda: SimpleNamespace(Crc=lambda _: 17))
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(patch("h2_control.real.time", self))
        stack.enter_context(patch("h2_control.real_session.time", self))
        return modules[sdk + ".core.channel"]


class RealExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = ArmKinematics()
        cls.data = read_waypoints()
        cls.initial = np.array(cls.data["initial_q_rad"])
        cls.cfg = load_config()

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.output = io.StringIO()
        self.stack.enter_context(redirect_stdout(self.output))

    def config(self, confirm=False, *, wait_start=False):
        return SimpleNamespace(out=self.folder, controller="adaptive_precision", interface="eth0",
                               estop_file=self.folder / "stop", gain_scale=.5, confirm=confirm,
                               no_wait_start=not wait_start)

    def run_small_experiment(self, args, count=1):
        def make_legs(q, geo, heavy, cfg, margin):
            start = q if args.no_wait_start else self.initial
            dwell = sum(sampling_window(cfg))
            targets = [start + np.eye(7)[3] * .08, start + np.eye(7)[3] * .11]
            starts = [start, targets[0]]
            legs = [Leg("rp", "AB"[i], 1, plan_approach(starts[i], targets[i], cfg), dwell)
                    for i in range(count)]
            if not args.no_wait_start:
                transfer = plan_approach(q, start, cfg)
                legs.insert(0, Leg("transfer", "initial", 0, transfer, 1.))
            return legs
        return execute_real(args, self.arm, self.cfg, self.initial, make_legs)

    def assert_released(self, fake, at_home=True):
        fake.client.EnableArmSDK.assert_called_once_with()
        fake.client.DisableArmSDK.assert_called_once_with()
        self.assertEqual(fake.packets[0].weight, 0.)
        self.assertEqual(fake.packets[-1].weight, 0.)
        if at_home:
            np.testing.assert_allclose(fake.packets[-1].q, fake.home, atol=1e-12)
        self.assertEqual(fake.sub.Close.call_count, 1)

    def test_startup_checks_skip_diagnostics_when_no_telemetry_was_recorded(self):
        for failure, expected in (("fsm", "Unsupported/unreadable H2 FSM"),
                                  ("moving", "Upper body must be stationary"),
                                  ("torque", "Measured torque limit"),
                                  ("enable", "EnableArmSDK failed")):
            with self.subTest(failure=failure), ExitStack() as sub:
                fake = MockUnitree(self.initial)
                if failure == "fsm":
                    fake.client.GetFsmId.return_value = (0, 10)
                elif failure == "moving":
                    fake.dq[3] = .08
                elif failure == "torque":
                    fake.torque[-1] = 10.
                else:
                    fake.client.EnableArmSDK.return_value = 7
                fake.install(sub)
                analyze = sub.enter_context(patch.object(diagnostics, "analyze"))
                args = self.config()
                args.out = self.folder / failure
                with self.assertRaisesRegex(RuntimeError, expected):
                    self.run_small_experiment(args)
                if failure == "enable":
                    fake.client.EnableArmSDK.assert_called_once_with()
                    fake.client.DisableArmSDK.assert_called_once_with()
                else:
                    fake.client.EnableArmSDK.assert_not_called()
                    fake.client.DisableArmSDK.assert_not_called()
                self.assertFalse(fake.packets)
                self.assertFalse(args.out.exists())
                analyze.assert_not_called()

    def test_takeover_holds_left_arm_and_head_with_latest_measured_torque(self):
        fake = MockUnitree(MEASURED_HOME, held=MEASURED_HELD)
        fake.install(self.stack)
        measured = dict(zip(HELD_JOINTS, (.12, 5.559, -.4, 1.8, -.2, .13, -.11, -.882, .08)))

        def prepare(_q, _held):
            fake.held_tau.update(measured)
            fake.held[1] += .001
            fake.refresh()

        backend = RealBackend("eth0", self.arm, self.cfg, prepare=prepare)
        gains = np.column_stack(([*LEFT_HOLD_KP, 40., 40.], [*LEFT_HOLD_KD, 2., 2.]))
        sent = []

        def record(_packet):
            motors = [backend.cmd.motor_cmd[i] for i in HELD_JOINTS]
            sent.append([(m.q, m.dq, m.tau, m.kp, m.kd) for m in motors])

        fake.on_packet = record
        with backend:
            self.assertEqual(backend.hold_tau, measured)
            self.assertEqual(fake.packets[-1].weight, 1.)
        self.assert_released(fake)
        self.assertTrue(any(0. < packet.weight < 1. for packet in fake.packets))
        expected = np.column_stack((fake.held, np.zeros(len(HELD_JOINTS)), list(measured.values()), gains))
        np.testing.assert_allclose(sent, np.broadcast_to(expected, (len(sent), *expected.shape)))

    def test_takeover_rejects_invalid_or_over_limit_held_torque(self):
        for i, torque in ((15, None), (16, np.nan), (16, 30.1), (21, -5.1), (29, -15.1), (30, np.inf)):
            with self.subTest(motor=i, torque=torque), ExitStack() as sub:
                fake = MockUnitree(MEASURED_HOME, held=MEASURED_HELD)
                fake.install(sub)
                fake.held_tau[i] = torque
                with self.assertRaisesRegex(RuntimeError, rf"Unsafe held torque: motor {i}\b"):
                    with RealBackend("eth0", self.arm, self.cfg):
                        self.fail("Unsafe held torque allowed takeover")
                fake.client.EnableArmSDK.assert_not_called()
                fake.publish.Write.assert_not_called()

    def test_held_deviation_error_reports_motor_and_signed_delta(self):
        backend = RealBackend("eth0", self.arm, self.cfg)
        backend.hold = dict(zip(HELD_JOINTS, MEASURED_HELD))
        motors = [SimpleNamespace(q=0., dq=0., tau_est=0.) for _ in range(35)]
        for i, q in backend.hold.items():
            motors[i].q = q
        state = SimpleNamespace(motor_state=motors)
        for i, delta in ((16, .038), (29, -.039)):
            with self.subTest(motor=i):
                motors[i].q = backend.hold[i] + delta
                with self.assertRaises(RuntimeError) as error:
                    backend.feedback(state)
                self.assertEqual(str(error.exception), f"Held left arm/head deviated: motor {i} delta={delta:+.3f} rad")
                motors[i].q = backend.hold[i]

    def test_measured_standing_pose_checks_rp_and_all_24_points_then_returns(self):
        for stages in (("rp",), STAGES):
            with self.subTest(stages=stages), ExitStack() as sub:
                fake = MockUnitree(MEASURED_HOME, held=MEASURED_HELD)
                fake.install(sub)
                out = self.folder / ("rp" if stages == ("rp",) else "all")
                confirm = sub.enter_context(patch("h2_control.real_session.Confirmation"))
                poller = confirm.return_value.__enter__.return_value
                poller.poll.return_value = ""
                if stages == ("rp",):
                    cli = ROOT / "scripts" / "check_real_rp.py"
                    sub.enter_context(patch.object(sys, "argv", [str(cli), "--confirm", "--out", str(out)]))
                    runpy.run_path(str(cli), run_name="__main__")
                    self.assertEqual(poller.begin.call_count, 4)
                else:
                    run_experiment.main(["--mode", "real", "--stage", "all", "--repeats", "1", "--out", str(out)])
                    poller.begin.assert_called_once_with()

                rows = csv_rows(out / "fk_errors.csv")
                self.assertEqual([(row["stage"], row["point_id"]) for row in rows],
                                 [(stage, point["point_id"]) for stage in stages for point in self.data[stage]])
                session = json.loads((out / "real_run.json").read_text())
                np.testing.assert_array_equal(session["q_home_rad"], MEASURED_HOME)
                self.assertAlmostEqual(session["entry_support_margin_m"] * 1000, 55.06, places=2)
                self.assertAlmostEqual(session["min_support_margin_m"] * 1000, 50.06, places=2)
                self.assertEqual(session["max_com_shift_m"], .030)
                self.assertTrue(any(row["stage"] == "return" and row["point_id"] == "home"
                                    for row in csv_rows(out / "telemetry.csv")))
                self.assert_released(fake)

    def test_takeover_below_support_floor_cannot_enable_arm_sdk(self):
        fake = MockUnitree(LOW_SUPPORT_POSE, held=MEASURED_HELD)
        transport = fake.install(self.stack)
        with self.assertRaisesRegex(RuntimeError, "Takeover support margin .* below 40 mm"):
            self.run_small_experiment(self.config())
        transport.ChannelPublisher.assert_not_called()
        fake.client.EnableArmSDK.assert_not_called()
        self.assertFalse(fake.packets)

    def test_real_path_and_feedback_reject_excess_shift_or_low_support(self):
        # A different entry pose has enough support to take over, but K13 is too far from its CoM.
        home = np.deg2rad([20., -25., 0., 85., 0., 0., 0.])
        held = dict(zip(held_joint_names(self.arm), MEASURED_HELD))
        geo, heavy = real_geometry(self.arm, held, reference_q=home)
        entry_support = min(geo.standing.metrics(home)[3], heavy.metrics(home)[3])
        self.assertGreater(entry_support, .040)
        cfg = {**self.cfg, "max_com_shift_m": .030, "min_support_margin_m": entry_support - .005}
        robot = Mock(last_write=0., q_home=home)
        loop = RealLoop(robot, SimpleNamespace(model=self.arm), Mock(), geo, heavy, cfg, StopRequest())
        k13 = np.array(next(row["q_target_rad"] for row in self.data["calib"] if row["point_id"] == "K13"))
        zeros = np.zeros(7)
        for reason, q in (("support", LOW_SUPPORT_POSE), ("shift", k13)):
            with self.subTest(reason=reason):
                _, _, shift, support = heavy.metrics(q)
                self.assertEqual(shift >= cfg["max_com_shift_m"], reason == "shift")
                self.assertEqual(support < cfg["min_support_margin_m"], reason == "support")
                with self.assertRaisesRegex(ValueError, "Path violates standing CoM bounds"):
                    checked_path(plan_approach(home, q, cfg), self.arm, geo, heavy, cfg)
                robot.feedback.return_value = ArmFeedback(q, zeros, zeros)
                with self.assertRaisesRegex(RuntimeError, "Measured whole-body CoM outside standing bounds"):
                    loop.send(0., ("calib", "K13", 1), "hold", q, zeros)
        robot.send.assert_not_called()

    def test_normal_home_fade_and_fk_feedback_window(self):
        fake = MockUnitree(self.initial, bias=[.0003, 0., 0., 0., 0., 0., 0.])
        fake.install(self.stack)
        analyze = diagnostics.analyze

        def analyze_after_release(directory):
            fake.client.DisableArmSDK.assert_called_once_with()
            self.assertEqual(csv_rows(directory / "telemetry.csv")[-1]["phase"], "ramp_out")
            return analyze(directory)

        with patch.object(diagnostics, "analyze", side_effect=analyze_after_release) as report:
            row, = self.run_small_experiment(self.config())
        report.assert_called_once_with(self.folder)
        target = self.initial + np.eye(7)[3] * .08
        expected = self.arm.fk(target + fake.bias)[:3, 3] - self.arm.fk(target)[:3, 3]
        np.testing.assert_allclose([row[f"fk_d{a}_mm"] for a in "xyz"], expected * 1000, atol=1e-9)
        self.assertAlmostEqual(row["fk_position_error_mm"], np.linalg.norm(expected) * 1000)
        self.assertAlmostEqual(row["fk_orientation_error_deg"], np.rad2deg(.0003), places=7)
        self.assertAlmostEqual(row["max_steady_joint_error_deg"], np.rad2deg(.0003), places=7)
        self.assertEqual(row["n_frames"], 100)
        self.assertAlmostEqual(row["peak_torque_percent"], 9)
        csv_row, = csv_rows(self.folder / "fk_errors.csv")
        self.assertEqual((csv_row["point_id"], csv_row["trial"], csv_row["n_frames"]), ("A", "1", "100"))
        event, = csv_rows(self.folder / "events.csv")
        self.assertEqual(event["event"], "arrived")
        self.assertIn("逐点 FK 误差汇总", self.output.getvalue())
        self.assert_released(fake)
        logs = csv_rows(self.folder / "telemetry.csv")
        self.assertEqual(len(logs), len(csv_rows(self.folder / "joints.csv")))
        fade = [r for r in logs if r["phase"] == "ramp_out"]
        self.assertAlmostEqual(float(fade[-1]["time_s"]) - float(fade[0]["time_s"]), 2., places=5)
        self.assertTrue(any(r["stage"] == "return" and r["phase"] == "move" for r in logs))
        tuning = json.loads((self.folder / diagnostics.SUMMARY_FILENAME).read_text())
        visit, = tuning["visits"]
        self.assertEqual(visit["window_frames"], row["n_frames"])
        self.assertAlmostEqual(visit["steady_tcp_mean_mm"], row["fk_position_error_mm"])
        self.assertIn("调参建议", (self.folder / diagnostics.REPORT_FILENAME).read_text())
        lines = [line for line in self.output.getvalue().splitlines() if "调参" in line]
        self.assertEqual(lines, [f"调参报告已保存至 {self.folder / diagnostics.REPORT_FILENAME}"])

    def test_start_wait_holds_at_100hz_then_runs_three_second_dwells_and_ramps_gains(self):
        fake = MockUnitree(self.initial - np.eye(7)[3] * .06)
        fake.install(self.stack)
        ramp = []
        ramp_frames = round(self.cfg["weight_ramp_s"] * self.cfg["control_hz"]) + 1

        def capture_gains(packet):
            if len(ramp) <= ramp_frames:
                motors = fake.last_motor_cmd
                ramp.append((packet.weight, motors[22].kp, motors[22].kd, motors[15].kp, motors[15].kd))

        fake.on_packet = capture_gains
        with patch("h2_control.real_session.Confirmation") as confirmation:
            poller = confirmation.return_value.__enter__.return_value
            poller.poll.side_effect = [None] * 125 + [""]
            rows = self.run_small_experiment(self.config(wait_start=True), count=2)
        poller.begin.assert_called_once_with()
        self.assertEqual([r['point_id'] for r in rows], ['A', 'B'])
        logs = csv_rows(self.folder / 'telemetry.csv')
        waiting = [r for r in logs if r["phase"] == "wait_start"]
        self.assertEqual(len(waiting), 126)
        self.assertEqual({(r["stage"], r["point_id"], r["trial"]) for r in waiting}, {("transfer", "initial", "0")})
        times = np.array([float(r["time_s"]) for r in waiting])
        np.testing.assert_allclose(np.diff(times), .01, atol=1e-6)
        np.testing.assert_allclose([[float(r[f"q_des{i}"]) for i in range(1, 8)] for r in waiting],
                                   np.broadcast_to(self.initial, (len(waiting), 7)))
        np.testing.assert_array_equal([[float(r[f"dq_des{i}"]) for i in range(1, 8)] for r in waiting],
                                      np.zeros((len(waiting), 7)))
        first_a = next(r for r in logs if r["stage"] == "rp")
        first_b = next(r for r in logs if r["stage"] == "rp" and r["point_id"] == "B")
        initial_hold = next(r for r in logs if r["stage"] == "transfer" and r["phase"] == "hold")
        self.assertAlmostEqual(times[0] - float(initial_hold["time_s"]), 1., places=5)
        self.assertAlmostEqual(float(first_a["time_s"]) - times[-1], .01, places=5)
        self.assertAlmostEqual(float(first_b["time_s"]) - rows[0]["time_s"], 3., places=5)
        windows = [r for r in logs if r["stage"] == "rp" and r["point_id"] == "A" and r["phase"] == "window"]
        self.assertEqual(len(windows), 100)
        self.assertAlmostEqual(float(windows[0]["time_s"]) - rows[0]["time_s"], 2., places=5)
        self.assertNotIn('confirm', {row['phase'] for row in logs})
        info = json.loads((self.folder / 'real_run.json').read_text())
        for field in ('kp', 'kd', 'ki'):
            np.testing.assert_array_equal(info[field], self.cfg[field])
        self.assertEqual(info['startup_gain_scale'], .5)
        self.assertEqual(info['profile'], self.cfg['profile'])
        self.assertEqual(info['trajectory_speed_scale'], .5)
        self.assertEqual(info['max_tracking_error_rad'], .08)
        self.assertEqual(info['quick_release_s'], 1.)
        self.assertTrue(info['integral_during_motion'])
        blend = np.array(ramp)
        self.assertEqual(blend[ramp_frames - 1, 0], 1.)
        right_start = np.array([self.cfg["kp"][0], self.cfg["kd"][0]]) * .5
        right_end = np.array([info["kp"][0], info["kd"][0]])
        np.testing.assert_allclose(blend[:, 1:3], right_start + blend[:, :1] * (right_end - right_start))
        np.testing.assert_allclose(blend[:, 3:], np.broadcast_to([LEFT_HOLD_KP[0], LEFT_HOLD_KD[0]], (len(blend), 2)))
        diagnostic = json.loads((self.folder / diagnostics.SUMMARY_FILENAME).read_text())
        self.assertEqual([(v["point_id"], v["window_frames"]) for v in diagnostic["visits"]], [("A", 100), ("B", 100)])
        self.assert_released(fake)

    def test_run_directories_preserve_old_logs_and_same_second_runs(self):
        base = self.folder / 'rp'
        base.mkdir()
        original = base / 'telemetry.csv'
        original.write_text('previous measurement\n')
        with patch('h2_control.real_session.datetime') as date:
            date.now.return_value.strftime.return_value = '20261204_210000'
            first = new_run_directory(base)
            second = new_run_directory(base)
        self.assertEqual(original.read_text(), 'previous measurement\n')
        self.assertEqual(first.name, 'rp_20261204_210000')
        self.assertEqual(second.name, 'rp_20261204_210000_02')
        self.assertTrue((first / 'real_run.json').is_file())
        self.assertTrue((second / 'real_run.json').is_file())

    def test_preflight_and_empty_failed_retry_leave_previous_logs_intact(self):
        fake = MockUnitree(self.initial)
        fake.install(self.stack)
        args = self.config()
        args.out = self.folder / "rp"
        args.out.mkdir()
        old = args.out / "telemetry.csv"
        old.write_text("previous measurement\n")

        def reject(*_):
            raise ValueError("blocked path")

        with self.assertRaisesRegex(ValueError, "blocked path"):
            execute_real(args, self.arm, self.cfg, self.initial, reject)
        fake.client.EnableArmSDK.assert_not_called()
        fake.client.EnableArmSDK.return_value = 7
        with self.assertRaisesRegex(RuntimeError, "EnableArmSDK failed"):
            self.run_small_experiment(args)
        self.assertEqual(list(self.folder.iterdir()), [args.out])
        self.assertEqual(old.read_text(), "previous measurement\n")

    def test_single_ctrl_c_in_motion_brakes_then_returns(self):
        fake = MockUnitree(self.initial)
        fake.install(self.stack)
        stop = []

        def one_interrupt(packet):
            if not stop and packet.weight == 1. and packet.q[3] > self.initial[3] + .01 and packet.dq[3] > 0:
                stop.append(packet)
                signal.raise_signal(signal.SIGINT)

        fake.on_packet = one_interrupt
        self.assertEqual(self.run_small_experiment(self.config()), [])
        self.assertEqual(len(stop), 1)
        self.assertIn("收到停止请求，正在安全归位", self.output.getvalue())
        self.assert_released(fake)
        logs = csv_rows(self.folder / "telemetry.csv")
        brake = [r for r in logs if r["phase"] == "brake"]
        self.assertGreater(len(brake), 30)
        self.assertAlmostEqual(float(brake[0]["q_des4"]), stop[0].q[3])
        self.assertAlmostEqual(float(brake[0]["dq_des4"]), stop[0].dq[3])
        self.assertEqual(float(brake[-1]["dq_des4"]), 0.)
        tuning = json.loads((self.folder / diagnostics.SUMMARY_FILENAME).read_text())
        visit, = tuning["visits"]
        self.assertEqual((visit["stage"], visit["point_id"], visit["window_frames"]), ("rp", "A", 0))
        self.assertTrue((self.folder / diagnostics.REPORT_FILENAME).is_file())

    def test_stop_during_entry_transfer_reports_available_telemetry(self):
        fake = MockUnitree(self.initial)
        fake.install(self.stack)
        interrupted = []

        def stop_during_transfer(packet):
            if not interrupted and packet.q[3] > self.initial[3] + .01:
                interrupted.append(packet)
                signal.raise_signal(signal.SIGTERM)

        def make_legs(q, geo, heavy, cfg, margin):
            path = plan_approach(q, q + np.eye(7)[3] * .08, cfg)
            return [Leg("transfer", "initial", 0, path, 2.)]

        fake.on_packet = stop_during_transfer
        self.assertEqual(execute_real(self.config(), self.arm, self.cfg, self.initial, make_legs), [])
        self.assertEqual(len(interrupted), 1)
        self.assert_released(fake)
        tuning = json.loads((self.folder / diagnostics.SUMMARY_FILENAME).read_text())
        self.assertEqual(tuning["visits"], [])
        self.assertAlmostEqual(tuning["joints"][-1]["peak_torque_percent"], 9.)
        self.assertIn("整段力矩见上表", (self.folder / diagnostics.REPORT_FILENAME).read_text())

    def test_confirm_keeps_100_hz_hold_then_q_returns_home(self):
        fake = MockUnitree(self.initial)
        fake.install(self.stack)
        p = Mock()
        p.__enter__ = Mock(return_value=p)
        p.__exit__ = Mock(return_value=False)
        p.poll.side_effect = [None] * 3 + [""] + [None] * 125 + ["q"]
        self.stack.enter_context(patch("h2_control.real_session.Confirmation", return_value=p))
        rows = self.run_small_experiment(self.config(confirm=True, wait_start=True), count=2)
        self.assertEqual([r["point_id"] for r in rows], ["A"])
        self.assertEqual(p.begin.call_count, 2)
        logs = csv_rows(self.folder / "telemetry.csv")
        self.assertEqual(sum(r["phase"] == "wait_start" for r in logs), 4)
        held = [r for r in logs if r["phase"] == "confirm"]
        self.assertEqual(len(held), 126)
        np.testing.assert_allclose(np.diff([float(r["time_s"]) for r in held]), .01, atol=1e-6)
        self.assertEqual({r["q_des4"] for r in held}, {str(self.initial[3] + .08)})
        self.assertEqual({r["dq_des4"] for r in held}, {"0.0"})
        self.assert_released(fake)

    def test_start_wait_stops_without_visiting_targets(self):
        signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        previous_handlers = [signal.getsignal(s) for s in signals]
        for action in ("q", "eof", "hangup", "interrupt", "second_interrupt", "estop"):
            with self.subTest(action=action), ExitStack() as sub:
                fake = MockUnitree(self.initial - np.eye(7)[3] * .06)
                fake.install(sub)
                read_fd, write_fd = os.pipe()
                reader = sub.enter_context(os.fdopen(read_fd, "rb", buffering=0))
                sender = sub.enter_context(os.fdopen(write_fd, "wb", buffering=0))
                sub.enter_context(patch.object(sys, "stdin", reader))
                output = sub.enter_context(redirect_stdout(io.StringIO()))
                args = self.config(wait_start=True)
                args.out = self.folder / action
                args.estop_file = self.folder / f"stop_{action}"
                triggered = []

                def interrupt_at_prompt(_packet):
                    if triggered or "已到达起始位 initial_q。" not in output.getvalue():
                        return
                    triggered.append(True)
                    self.assertFalse(os.get_blocking(read_fd))
                    if action == "q":
                        sender.write(b"q\n")
                    elif action in ("eof", "hangup"):
                        sender.close()
                        if action == "hangup":
                            signal.raise_signal(signal.SIGHUP)
                    elif action == "estop":
                        args.estop_file.touch()
                    else:
                        signal.raise_signal(signal.SIGINT)
                        if action == "second_interrupt":
                            signal.raise_signal(signal.SIGINT)

                fake.on_packet = interrupt_at_prompt
                immediate = action in ("second_interrupt", "estop")
                if immediate:
                    with self.assertRaisesRegex(RuntimeError, "原地释放|External stop requested"):
                        self.run_small_experiment(args)
                    self.assert_released(fake, at_home=False)
                    np.testing.assert_allclose(fake.packets[-1].q, self.initial, atol=1e-12)
                else:
                    self.assertEqual(self.run_small_experiment(args), [])
                    self.assert_released(fake)
                self.assertEqual(triggered, [True])
                self.assertTrue(os.get_blocking(read_fd))
                self.assertEqual([signal.getsignal(s) for s in signals], previous_handlers)
                self.assertEqual(csv_rows(args.out / "events.csv"), [])
                self.assertEqual(csv_rows(args.out / "fk_errors.csv"), [])
                logs = csv_rows(args.out / "telemetry.csv")
                self.assertTrue(any(r["phase"] == "wait_start" for r in logs))
                self.assertFalse(any(r["stage"] in STAGES for r in logs))
                self.assertEqual(any(r["stage"] == "return" and r["point_id"] == "home" for r in logs), not immediate)

    def test_confirmation_polls_partial_input_without_blocking(self):
        read, write = os.pipe()
        self.stack.callback(os.close, write)
        with os.fdopen(read, "rb") as stream, Confirmation(stream) as poller:
            poller.begin()
            self.assertIsNone(poller.poll())
            os.write(write, b"q")
            self.assertIsNone(poller.poll())
            os.write(write, b"\n")
            self.assertEqual(poller.poll(), "q")

    def test_second_ctrl_c_or_estop_during_return_releases_in_place(self):
        for stop_kind in ("second_signal", "stop_file", "stale_feedback"):
            with self.subTest(stop_kind=stop_kind), ExitStack() as sub:
                fake = MockUnitree(self.initial)
                fake.install(sub)
                args = self.config()
                args.out = self.folder / stop_kind
                raised = []
                interrupted = []

                def trigger(packet):
                    if packet.weight != 1. or raised:
                        return
                    if stop_kind == "second_signal" and not interrupted and packet.q[3] > self.initial[3] + .02:
                        interrupted.append(True)
                        signal.raise_signal(signal.SIGINT)
                    if packet.dq[3] < -.005 and packet.q[3] > self.initial[3] + .012:
                        raised.append(packet)
                        if stop_kind == "second_signal":
                            signal.raise_signal(signal.SIGINT)
                        elif stop_kind == "stop_file":
                            args.estop_file.touch()
                        else:
                            fake.update = False

                fake.on_packet = trigger
                with self.assertRaises((RuntimeError, TimeoutError)):
                    self.run_small_experiment(args)
                self.assertEqual(len(raised), 1)
                fake.client.DisableArmSDK.assert_called_once_with()
                if stop_kind != "stale_feedback":
                    self.assert_released(fake, at_home=False)
                    release = [p for p in fake.packets if p.t > raised[0].t]
                    self.assertEqual(len(release), 101)
                    np.testing.assert_allclose(np.diff([p.t for p in release]), .01, atol=1e-10)
                    self.assertTrue(np.all(np.diff([p.weight for p in release]) <= 0))
                    np.testing.assert_allclose([p.q for p in release], np.broadcast_to(raised[0].q, (101, 7)))
                    np.testing.assert_array_equal([p.dq for p in release], np.zeros((101, 7)))
                    np.testing.assert_allclose([p.tau for p in release], [self.arm.gravity(p.measured_q) for p in release])
                if args.estop_file.exists():
                    args.estop_file.unlink()

    def test_fault_release_clamps_gravity_and_skips_hard_limit_or_missing_feedback(self):
        budget = TAU_MAX * self.cfg["torque_fraction"]
        for failure in (None, "hard_limit", "stale"):
            with self.subTest(failure=failure), ExitStack() as sub:
                fake = MockUnitree(self.initial)
                fake.install(sub)
                robot = RealBackend("fake", self.arm, self.cfg)
                with robot:
                    last = robot.last_command
                    last.tau = np.full(7, 1.)
                    before = len(fake.packets)
                    if failure == "hard_limit":
                        fake.q = self.arm.upper.copy()
                        fake.refresh()
                    elif failure == "stale":
                        fake.update = False
                        fake.sleep(self.cfg["feedback_timeout_s"] + .01)
                    robot.fault = "Command deadline missed"
                    with patch.object(self.arm, "gravity", return_value=-2 * budget):
                        robot.close()
                    released = fake.packets[before:]
                    if failure:
                        self.assertFalse(released)
                    else:
                        self.assertEqual(len(released), 101)
                        np.testing.assert_allclose([p.tau for p in released], np.broadcast_to(-budget, (101, 7)))
                        self.assertFalse(np.any(released[-1].kd))
                fake.client.DisableArmSDK.assert_called_once_with()

    def test_reference_tracking_is_checked_before_the_controller_can_clip_the_command(self):
        zeros = np.zeros(7)
        controller = Mock(model=self.arm)
        robot = Mock(last_write=0., q_home=self.initial, feedback=Mock(return_value=ArmFeedback(self.initial, zeros, zeros)))
        loop = RealLoop(robot, controller, Mock(), None, None, self.cfg, StopRequest())
        with self.assertRaisesRegex(RuntimeError, r"Reference tracking error: 0\.0810 rad > 0\.08 rad"):
            loop.send(0., ("rp", "A", 1), "move", self.initial + np.eye(7)[0] * .081, zeros)
        controller.update.assert_not_called()
        robot.send.assert_not_called()

    def test_diagnostic_failure_preserves_original_motion_fault(self):
        fake = MockUnitree(self.initial)
        fake.install(self.stack)
        args = self.config()

        def request_estop(packet):
            if packet.dq[3] > 0. and packet.q[3] > self.initial[3] + .01:
                args.estop_file.touch()

        fake.on_packet = request_estop
        with patch.object(diagnostics, "analyze", side_effect=OSError("磁盘写入失败")) as analyze, \
                patch.object(sys, "stderr", new_callable=io.StringIO) as notices:
            with self.assertRaisesRegex(RuntimeError, "External stop requested"):
                self.run_small_experiment(args)
        self.assert_released(fake, at_home=False)
        analyze.assert_called_once_with(self.folder)
        self.assertIn("调参报告生成失败", notices.getvalue())

    def test_return_uses_checked_initial_if_direct_fails(self):
        current = self.initial + np.eye(7)[0] * .05
        home = self.initial + np.eye(7)[3] * .05
        with patch("h2_control.real_session.checked_path", side_effect=[ValueError("bench"), None, None]) as check:
            paths = plan_return(current, home, self.initial, self.arm, None, None, self.cfg, 13.)
        self.assertEqual(len(paths), 2)
        np.testing.assert_array_equal(paths[0].start, current)
        np.testing.assert_array_equal(paths[0].end, self.initial)
        np.testing.assert_array_equal(paths[1].end, home)
        self.assertEqual([c.args[-1] for c in check.call_args_list], [13., 13., 13.])
        with patch("h2_control.real_session.checked_path", side_effect=ValueError("bench")):
            with self.assertRaises(ImmediateRelease):
                plan_return(current, home, self.initial, self.arm, None, None, self.cfg, 13.)

    def test_brake_continuous_without_running_past_target(self):
        goal = self.initial + np.eye(7)[3] * .3
        path = plan_approach(self.initial, goal, self.cfg)
        for elapsed in (0., path.duration / 2, .96 * path.duration):
            brake, offset = stopping_path(path, elapsed, np.array(self.cfg["acceleration"]))
            for actual, expected in zip(brake.sample(offset)[:2], path.sample(elapsed)[:2]):
                np.testing.assert_allclose(actual, expected, atol=1e-12)
            q, v, _ = brake.sample(brake.duration)
            self.assertLessEqual(q[3], goal[3] + 1e-12)
            np.testing.assert_allclose(v, 0., atol=1e-12)

    def test_stage_entrypoints_and_point_filter(self):
        named = {"rp": ["A", "B", "C"], "calib": [f"K{i:02d}" for i in range(1, 19)], "ap": ["D", "E", "F"]}
        for stage, points in named.items():
            with self.subTest(stage=stage), ExitStack() as sub:
                cli = ROOT / "scripts" / f"check_real_{stage}.py"
                sub.enter_context(patch.object(sys, "argv", [str(cli)]))
                run = sub.enter_context(patch.object(run_experiment, "run_real"))
                offline = sub.enter_context(patch.object(run_experiment, "preflight", return_value={"unique_paths": len(points)}))
                runpy.run_path(str(cli), run_name="__main__")
                args, data, cfg, stages, repeats = run.call_args.args
                self.assertEqual([r["point_id"] for r in data[stage]], points)
                self.assertEqual((args.interface, args.gain_scale, args.out, stages, repeats),
                                 ("eth0", .5, ROOT / "data/real_check" / stage, (stage,), 1))
                self.assertEqual(sampling_window(cfg), (2., 1.))
                self.assertFalse(args.no_wait_start)
                run.reset_mock()
                sys.argv += ["--points", points[0], "--dry-run", "--confirm", "--dwell-s", "5.0", "--profile", "no_ki"]
                runpy.run_path(str(cli), run_name="__main__")
                run.assert_not_called()
                preflight_data = offline.call_args.args[0]
                self.assertEqual([r["point_id"] for r in preflight_data[stage]], points[:1])
                self.assertEqual(sampling_window(offline.call_args.args[1]), (4., 1.))
                self.assertEqual(offline.call_args.args[1]["profile"], "no_ki")
                self.assertEqual(offline.call_args.args[1]["ki"], [0] * 7)
        with patch.object(run_experiment, "preflight", return_value={"unique_paths": 2}), patch.object(run_experiment, "run_real") as run:
            run_experiment.main(["--mode", "real", "--stage", "demo", "--repeats", "1",
                                 "--points", "D", "A", "--confirm", "--out", str(self.folder)])
            args, data, _, stages, repeats = run.call_args.args
            self.assertTrue(args.confirm)
            self.assertEqual((stages, repeats), (("rp", "ap"), 1))
            self.assertEqual([r["point_id"] for r in data["rp"] + data["ap"]], ["A", "D"])

    def test_simulation_cli_selects_profiles_and_rejects_unknown_name(self):
        with patch.object(run_experiment, "run_simulation") as run:
            for profile, mode in (("no_ki", "pd_gravity"), ("with_ki", "adaptive_precision")):
                run_experiment.main(["--mode", "sim", "--stage", "rp", "--points", "A", "--profile", profile])
                self.assertEqual(run.call_args.args[1], mode)
                self.assertEqual(run.call_args.kwargs["controller_config"]["profile"], profile)
                self.assertIn(f"控制档位 {profile}", self.output.getvalue())
            run.reset_mock()
            with patch.object(sys, "stderr", new_callable=io.StringIO) as errors, self.assertRaises(SystemExit):
                run_experiment.main(["--mode", "sim", "--stage", "rp", "--profile", "unknown"])
            self.assertIn("无效控制档位", errors.getvalue())
            run.assert_not_called()

    def test_analyze_reports_gravity_residual_and_tracking_without_sdk(self):
        dst = self.folder / "telemetry.csv"
        target = self.initial + np.eye(7)[3] * .035
        delta = np.eye(7)[3] * .0002
        with dst.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(diagnostics.TELEMETRY_COLUMNS.split(","))
            for i in range(-1, 364):
                t = i / 100
                if i in (-1, 360, 361, 362, 363):
                    stage, point, trial, phase = {
                        -1: ("transfer", "initial", 0, "wait_start"), 360: ("calib", "K01", 1, "confirm"),
                        361: ("return", "brake", 0, "brake"), 362: ("return", "home", 1, "move"),
                        363: ("session", "-", 0, "ramp_out"),
                    }[i]
                    writer.writerow([t, stage, point, trial, phase, *self.initial, *np.ones(7),
                                     *target, *np.zeros(7), *np.zeros(7), *np.ones(7)])
                    continue
                moving = i < 60
                q_des = self.initial + (target - self.initial) * min(i / 60, 1.)
                q = q_des - (delta if not moving else delta * 50)
                g = self.arm.gravity(q)
                writer.writerow([t, "calib", "K01", 1, "move" if moving else "hold",
                                 *q, *(np.eye(7)[3] * .03 if moving else np.zeros(7)),
                                 *q_des, *np.zeros(7), *(g + .2), *(g + .6)])
        (self.folder / "events.csv").write_text("time_s,stage,point_id,trial,event\n0.6,calib,K01,1,arrived\n")
        result = diagnostics.analyze(self.folder)
        self.assertEqual(result, json.loads((self.folder / diagnostics.SUMMARY_FILENAME).read_text()))
        axis = result["joints"][3]
        self.assertAlmostEqual(axis["static_tau_est_minus_g_nm"], .6)
        self.assertAlmostEqual(axis["static_tau_ff_minus_g_nm"], .2)
        self.assertAlmostEqual(axis["max_motion_tracking_rad"], .01)
        self.assertAlmostEqual(axis["motion_velocity_error_rms_rad_s"], .03)
        visit, = result["visits"]
        self.assertEqual(visit["window_frames"], 100)
        self.assertEqual((result["settle_s"], result["window_s"]), (2., 1.))
        self.assertAlmostEqual(visit["steady_tcp_mean_mm"], np.linalg.norm(
            self.arm.fk(target - delta)[:3, 3] - self.arm.fk(target)[:3, 3]) * 1000)
        self.assertIn("调参建议", (self.folder / diagnostics.REPORT_FILENAME).read_text())
        self.assertEqual(self.output.getvalue(), "")

    def test_analyze_single_frame_reports_torque_without_steady_metrics(self):
        zeros = np.zeros(7)
        with (self.folder / "telemetry.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(diagnostics.TELEMETRY_COLUMNS.split(","))
            writer.writerow([0., "rp", "A", 1, "hold",
                             *self.initial, *zeros, *self.initial, *zeros, *zeros, *np.ones(7)])
        result = diagnostics.analyze(self.folder)
        visit, = result["visits"]
        self.assertEqual(visit["window_frames"], 0)
        self.assertIsNone(visit["tcp_settling_s"])
        self.assertAlmostEqual(result["joints"][-1]["peak_torque_percent"], 10.)
        self.assertIsNone(result["joints"][-1]["motion_velocity_error_rms_rad_s"])

    def test_diagnostic_window_keeps_frame_just_before_end(self):
        origin = 1_796_388_000.
        zeros = np.zeros(7)
        with (self.folder / 'telemetry.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(diagnostics.TELEMETRY_COLUMNS.split(','))
            for i in range(101):
                stamp = origin + 1. + i / 100 if i < 100 else origin + 2. - 2e-7
                q = self.initial + np.eye(7)[3] * (.001 if i < 100 else .002)
                writer.writerow([stamp, 'rp', 'A', 1, 'hold',
                                 *q, *zeros, *self.initial, *zeros, *zeros, *zeros])
        (self.folder / 'events.csv').write_text(
            f'time_s,stage,point_id,trial,event\n{origin},rp,A,1,arrived\n')
        (self.folder / "real_run.json").write_text('{"settle_s": 1.0, "window_s": 1.0, "control_hz": 100}\n')
        visit, = diagnostics.analyze(self.folder)['visits']
        self.assertEqual(visit['window_frames'], 101)
        distances = [np.linalg.norm(self.arm.fk(self.initial + np.eye(7)[3] * e)[:3, 3]
                                   - self.arm.fk(self.initial)[:3, 3]) * 1000 for e in (.001, .002)]
        self.assertAlmostEqual(visit['steady_tcp_mean_mm'], (100 * distances[0] + distances[1]) / 101)


if __name__ == "__main__":
    unittest.main()

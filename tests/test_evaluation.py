"""Offline checks with synthetic state, policy and simulator inputs."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import protocol
from evaluation.verify import audit
from methods.closed import protocol as closed
from scenes.verify import PARAMS, TAGS, TASKS, case_spec, layout_of, load_case, verify_pair


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # No simulator is constructed. Lists stand in for copyable arrays.
        with patch.dict(sys.modules, {
            "numpy": SimpleNamespace(asarray=list, array=list, random=Mock()),
            "omegaconf": SimpleNamespace(OmegaConf=object),
            "rlinf.envs.sim.libero.libero_env": SimpleNamespace(LiberoEnv=object),
            "mujoco": SimpleNamespace(),
            "liberopro.liberopro.envs": SimpleNamespace(OffScreenRenderEnv=object),
        }):
            cls.adapter = runpy.run_path(str(ROOT / "evaluation/runtime.py"))["ObservedEnv"]
            simulation = runpy.run_path(str(ROOT / "scenes/simulate.py"))
            cls.replay = staticmethod(simulation["replay"])
            cls.qualify = staticmethod(simulation["qualify_reach"])

    def simulate(self, done_at=None, success_at=None):
        base = SimpleNamespace(
            step=lambda action: ({}, 0, step == done_at, {}),
            check_success=lambda: step == success_at,
            get_sim_state=lambda: [0.0],
            sim=SimpleNamespace(data=SimpleNamespace(time=0.0)),
        )
        env = self.adapter(base, {"id": "synthetic"}, [])
        for step in range(1, 17):
            obs, _, _, _ = env.step([0.0] * 7)
            if step >= 15:
                self.assertEqual(obs["_native_step"]["step"], step - 15)
        return obs["_native_step"]

    def test_transient_warmup_terminal(self):
        for step in range(1, 16):
            with self.subTest(step=step), self.assertRaisesRegex(RuntimeError, "warmup"):
                self.simulate(done_at=step)
        with self.assertRaisesRegex(RuntimeError, "warmup"):
            self.simulate(success_at=4)

    def test_first_policy_action_can_terminate(self):
        native = self.simulate(done_at=16, success_at=16)
        self.assertTrue(native["terminated"] and native["success"])

    def test_scene_replay_stops_on_success_without_done(self):
        env = Mock()
        env.step.side_effect = [({}, 0, False, {})] * 4 + [AssertionError("Stepped past success")]
        env.check_success.side_effect = lambda: env.step.call_count == 4
        with self.assertRaisesRegex(ValueError, "warmup"):
            self.replay(env, 1, [])
        self.assertEqual(env.step.call_count, 4)

    def test_collision_at_last_waypoint_invalidates_the_path(self):
        # Two waypoints per candidate. Every approach collides only at its endpoint.
        checks = Mock(side_effect=[set()] + [set(), {"obstacle"}] * 10)
        data = SimpleNamespace(site_xpos=[[0.0] * 3], qpos=[0.0])
        arrays = SimpleNamespace(asarray=list, linspace=lambda *_: [], vstack=lambda _: [1, 2])
        engine = SimpleNamespace(mj_name2id=lambda *_: 0, mjtObj=SimpleNamespace(mjOBJ_SITE=0),
                                 mj_forward=lambda *_: None)
        with patch.dict(self.qualify.__globals__, np=arrays, mujoco=engine,
                        solve_position=lambda *_: 0.0, conflicts=checks):
            with self.assertRaisesRegex(RuntimeError, "No collision-checked approach"):
                self.qualify(None, data, "fixture", None, 0)


class ProtocolTests(unittest.TestCase):
    def test_resets_must_match_within_each_suite(self):
        first = dict(closed.claim(closed.SUITES[0], "b", 0, 1, 0), initial_state_sha256="one")
        other = dict(closed.claim(closed.SUITES[1], "b", 0, 1, 0), initial_state_sha256="two")
        closed.verify_reset_agreement([first, other])
        with self.assertRaises(ValueError):
            closed.verify_reset_agreement([first, dict(first, initial_state_sha256="two")])

    def test_key_and_reset(self):
        key = protocol.SUITES[0], "example", 0, 50, 0
        rid, seed = protocol.test_key(*key)
        self.assertEqual(rid, 0)
        self.assertEqual((rid, seed), protocol.test_key(*key))
        self.assertNotEqual(seed, protocol.test_key(*key[:-1], 1)[1])
        self.assertEqual(protocol.test_reset(range(50), 0, 50, 0, rid, 50), 0)
        for actual in [(0, 1, 50), (1, 0, 50), (0, 0, 49)]:
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                protocol.test_reset(range(50), 0, 50, *actual)

    def test_same_trajectory_scored_at_each_boundary(self):
        for final in (1, 300, 301, 600, 601, 1000, 1001):
            with self.subTest(final=final):
                n = 0

                def step(action):
                    nonlocal n
                    n += 1
                    return n, 0, n == final, False, {}

                def predict(obs, seed, call):
                    self.assertEqual(obs, (call - 1) * 5)
                    return [[0.0] * 7] * 5, {}

                result = protocol.test_episode(0, step, predict, 1)
                self.assertEqual(n, min(final, 1000))
                self.assertEqual(result["success_at"], {k: final <= k for k in (300, 600, 1000)})
                self.assertEqual(result["calls"], (n + 4) // 5)

    def test_truncation_and_invalid_blocks(self):
        step = Mock(return_value=(1, 0, False, True, {}))
        result = protocol.test_episode(0, step, lambda *_: ([[0.0] * 7] * 5, {}), 1)
        self.assertTrue(result["truncated"])
        self.assertFalse(result["success"])
        for actions in ([[0.0] * 7] * 4, [[0.0] * 6] * 5, [[float("nan")] * 7] * 5):
            with self.assertRaisesRegex(ValueError, "proposal"):
                protocol.test_episode(0, step, lambda *_: (actions, {}), 1)
        step.assert_called_once()


def sample(folder, ordinal=0, alternate=False):
    """Generate one scalar NPY in memory. No simulator state is used."""
    key, bddl = case_spec(0, ordinal)
    if alternate:
        key, bddl = case_spec(0, ordinal, layout_of(bddl)[::-1])
    raw = struct.pack("<d", float(1 + 2 * ordinal + alternate))
    header = b"{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }".ljust(117) + b"\n"
    data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + raw
    state = sha256(raw).hexdigest()
    scene = sha256(b"fixture").hexdigest()
    replay = dict(cameras=dict.fromkeys(PARAMS["cameras"], "fixture"),
                  settled_state_sha256=sha256(b"settled" + raw).hexdigest())
    row = dict(key, file_sha256=sha256(data).hexdigest(), state_sha256=state, cpu_replay=replay,
               scene_sha256=scene, scene_state_sha256=sha256(f"{scene}:{state}".encode()).hexdigest())
    folder.mkdir()
    (folder / TASKS[0]).write_bytes(bddl)
    (folder / "case.json").write_text(json.dumps(row))
    (folder / "state.npy").write_bytes(data)
    return row


def episode(row):
    return dict(case=row["id"], task=row["task"], ordinal=row["ordinal"], suite=PARAMS["suite"],
                state_sha256=row["state_sha256"], scene_sha256=row["scene_sha256"],
                reset_seed=row["reset_seed"], policy_seed=row["policy_seed"], steps=2, success=False,
                native_terminated=False, native_truncated=True, reached_frozen_horizon=False,
                terminal="native_terminal",
                policy_queries=[dict(first_action_index=0, seed=protocol.derived(row["policy_seed"], 1))])


class LocalInputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.left = Path(tmp.name) / "left"
        self.right = Path(tmp.name) / "right"
        self.a = sample(self.left)
        self.b = sample(self.right, alternate=True)

    def test_layout_preserves_task_and_goal(self):
        for task, name in enumerate(TASKS):
            with self.subTest(task=task):
                raw = (ROOT / "scenes" / "original" / name).read_bytes()
                self.assertEqual(case_spec(task, 0)[1], raw)
                layout = layout_of(raw)[::-1]
                variant = case_spec(task, 0, layout)[1]
                self.assertEqual(layout_of(variant), layout)
                self.assertEqual(variant.split(b"(:init")[0], raw.split(b"(:init")[0])
                self.assertEqual(variant.split(b"(:goal")[1], raw.split(b"(:goal")[1])
        for invalid in (TAGS[:-1], TAGS[0] * len(TAGS), ""):
            with self.assertRaises(ValueError):
                case_spec(0, 0, invalid)

    def test_paired_seeds_and_distinct_states(self):
        verify_pair(load_case(self.left)[0], load_case(self.right)[0])
        for changed in (self.a, dict(self.b, ordinal=1), dict(self.b, state_sha256=self.a["state_sha256"]),
                        dict(self.b, reset_seed=-1), dict(self.b, policy_seed=-1)):
            with self.assertRaises(ValueError):
                verify_pair(self.a, changed)

    def test_changed_input(self):
        for filename in ("state.npy", TASKS[0]):
            path = self.left / filename
            raw = path.read_bytes()
            path.write_bytes(raw + b"!")
            with self.assertRaises(ValueError):
                load_case(self.left)
            path.write_bytes(raw)
        (self.left / "case.json").write_text(json.dumps(dict(self.a, reset_seed=-1)))
        with self.assertRaises(ValueError):
            load_case(self.left)

    def test_cli_with_synthetic_input(self):
        out = self.left / "result.json"
        out.write_text(json.dumps(episode(self.a)))
        for script, args in (("scenes/verify.py", ["--pair", self.left, self.right]),
                             ("evaluation/evaluate.py", [self.left]),
                             ("evaluation/verify.py", ["--case", self.left, out])):
            result = subprocess.run([sys.executable, "-I", "-S", "-B", ROOT / script, *args],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_result_audit(self):
        a, b = episode(self.a), episode(self.b)
        audit([self.a, self.b], [b, a])
        for results in ([a], [a, a], [a, dict(b, case="foreign")], [a, dict(b, native_truncated=False)],
                        [a, dict(b, terminal="task_success")], [a, dict(b, steps=6)],
                        [a, dict(b, policy_queries=[dict(first_action_index=0, seed=-1)])],
                        [a, dict(b, scene_sha256="wrong")]):
            with self.assertRaises(ValueError):
                audit([self.a, self.b], results)


if __name__ == "__main__":
    unittest.main()

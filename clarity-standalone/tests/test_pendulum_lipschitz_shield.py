"""Mathematical and actual-runtime checks for the local pendulum shield."""

import _bootstrap  # centralized package paths for direct and discovery runs
from fractions import Fraction as Q
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "rl"), str(ROOT / "sysml-models")]
from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield, NoCertifiedAction, exact
from clarity.pendulum.recoverability import value as recovery_value, K, W, positive_definite
from clarity.pendulum.recoverability import certified_data
from continuous_env import ContinuousSysMLEnv
from continuous_spec import ExactContinuousShield, UnsupportedContinuousContract

MODEL = ROOT / "sysml-models/uniform/pendulum/model.sysml"


class PendulumShieldTests(unittest.TestCase):
    def setUp(self):
        self.s = PendulumLipschitzShield(MODEL)

    def env(self):
        env = ContinuousSysMLEnv(str(MODEL), dt=.01, phase=2, max_steps=3000, rng_seed=42)
        self.addCleanup(env.close)
        return env

    def test_whole_voltage_range_passes_unchanged_at_rest(self):
        for voltage in [-10., -4., 0., 3., 10.]:
            selected, intervened, correction = self.s.select_state(voltage, [0., 0., 0.])
            self.assertEqual(selected, voltage)
            self.assertFalse(intervened)
            self.assertEqual(correction, 0.)
        self.assertLess(float(self.s.envelope([0., 0., 0.]).remainder), 1.746e-4)

    def test_old_exact_contract_rejects_current_permissive_model(self):
        with self.assertRaises(UnsupportedContinuousContract):
            ExactContinuousShield(str(MODEL))


    def test_interior_peak_is_checked(self):
        # Both quadratic endpoints are below its interior maximum.
        z = [0.1, 0., .001]
        e = self.s.envelope(z)
        desired_acceleration = Q(-2)
        u = (desired_acceleration-sum(a*exact(b) for a, b in zip(self.s.g, z)))/self.s.B[2]
        t = -exact(z[2])/desired_acceleration
        self.assertTrue(0 < t < self.s.h)
        middle = exact(z[0])+exact(z[2])*t+desired_acceleration*t*t/2
        e0 = exact(z[0])
        eh = e0+exact(z[2])*self.s.h+desired_acceleration*self.s.h**2/2
        self.assertGreater(middle, max(e0, eh))
        self.assertGreaterEqual(self.s.score(e, u)*self.s.limit, middle+e.remainder+self.s.epsilon)

    def test_native_endpoint_can_be_unavoidable(self):
        z = [float(self.s.limit)-.00001, 0., 1.]
        with self.assertRaises(NoCertifiedAction):
            self.s.select_state(-10., z)

    def test_nonfinite_and_changed_source_rejected(self):
        with self.assertRaises(ValueError):
            self.s.select_state(math.nan, [0., 0., 0.])
        with self.assertRaises(ValueError):
            self.s.select_state(0., [0., 0., math.inf])
        # A changed source is read, not refused by a pinned hash: the shield's hold is the new
        # SysML's (its recovery region is then checked exactly against it).
        from fractions import Fraction
        from clarity.pendulum.lipschitz_shield import hold_data
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.sysml"
            path.write_text(MODEL.read_text().replace("= 72.4 [", "= 72.5 ["))
            self.assertEqual(hold_data(path)['A'][2][0], Fraction('72.5'))
            self.assertEqual(hold_data(MODEL)['A'][2][0], Fraction('72.4'))

    def test_random_bounds_against_independent_linear_flow(self):
        # Independent nominal matrix exponential, not the shield's tube.
        a = np.array([[0., 0., 1.], [-41.6, -4.16, 1.37], [72.4, -4.11, -2.4]])
        b = np.array([0., 13.9, 13.7])
        t = np.linspace(0., .01, 301)
        phi = np.broadcast_to(np.eye(3), (len(t), 3, 3)).copy()
        term = phi.copy()
        gamma = np.zeros((len(t), 3))
        v = b.copy()
        for k in range(1, 16):
            term = term @ (t[:, None, None]*a)/k
            phi += term
            gamma += t[:, None]**k/math.factorial(k)*v
            v = a @ v
        rng = np.random.default_rng(44)
        transform = np.linalg.inv(np.linalg.cholesky(np.array(W, float)).T)
        checked = 0
        for _ in range(120):
            direction = rng.normal(size=3)
            z = transform @ (direction/np.linalg.norm(direction)*rng.uniform(.1, .999999))
            e = self.s.envelope(z)
            for proposal in [-10., 10., rng.uniform(-15, 15)]:
                u, _, _ = self.s.select_state(proposal, z)
                self.assertLessEqual(self.s.score(e, u), 1)
                curve = (phi @ np.array(z)+gamma*u)[:, 0]
                self.assertLessEqual(float(np.max(np.abs(curve)))+float(self.s.epsilon), float(self.s.limit)+1e-13)
                checked += 1
        self.assertGreater(checked, 300)


    def test_old_failed_state_is_outside_region_not_a_false_replacement_claim(self):
        z = [.3468901374177193, .06451796772898993, 2.8579347747444412]
        self.assertGreater(recovery_value(tuple(map(exact, z))), 1)
        with self.assertRaisesRegex(NoCertifiedAction, "outside certified recoverability"):
            self.s.select_state(-10., z)


    def test_latent_exploration_uses_distinct_certified_interior_voltages(self):
        z = [.1, 0., 1.]
        factor = (1-1e-7)/math.sqrt(float(recovery_value(tuple(map(exact, z)))))
        z = [v*factor for v in z]
        # Old voltage proposals all land on the same boundary.
        old = [self.s.select_state(a, z)[0] for a in [-1., 0., 1.]]
        self.assertEqual(len(set(old)), 1)
        selected = []
        for latent in [-2., -1., 0., 1., 2.]:
            u, changed, correction = self.s.select_latent_state(latent, z)
            self.assertFalse(changed)
            self.assertEqual(correction, 0.)
            self.assertLess(self.s.last["lower"], u)
            self.assertLess(u, self.s.last["upper"])
            self.assertLessEqual(self.s.score(self.s.envelope(z), u), 1)
            selected.append(u)
        self.assertEqual(selected, sorted(set(selected)))
        self.assertAlmostEqual(selected[2], (self.s.last["lower"]+self.s.last["upper"])/2)

    def test_latent_adapter_keeps_paused_state_binding_and_checks_extremes(self):
        env = self.env()
        self.s.configure_environment(env)
        env.reset()
        for latent in [-100., -1., 0., 1., 100.]:
            with patch.object(env._twin.engine, "step", wraps=env._twin.engine.step) as advance:
                u, changed, _ = self.s.select_latent_for_env(latent, env)
                self.assertEqual(advance.call_count, 0)
                self.assertFalse(changed)
                _, _, _, info = env.step([u])
                self.assertEqual(advance.call_count, 1)
                self.assertFalse(info["unsafe_executed"])
                self.assertEqual(info["shield"]["policy_latent"], latent)


    def test_missing_stale_and_wrong_command_certificates_rejected(self):
        env = self.env()
        self.s.configure_environment(env)
        env.reset()
        with self.assertRaises(ValueError):
            env.step([0.])
        self.s.select_for_env(1., env)
        with self.assertRaises(ValueError):
            env.step([2.])
        self.s.select_for_env(1., env)
        env._twin.engine.state["system::plant::armAngularVelocityRadiansPerSecond"] = .1
        with self.assertRaises(ValueError):
            env.step([1.])

    def test_voltage_domain_does_not_force_lqr(self):
        env = self.env()
        env.reset()
        _, _, _, info = env.step([1.])
        self.assertFalse(info["violated_requirements"])
        self.assertEqual(env.process_state["system::amplifier::executedVoltage"], 1.)


if __name__ == "__main__":
    unittest.main()

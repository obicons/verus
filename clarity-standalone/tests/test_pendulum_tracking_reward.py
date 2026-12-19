"""Reward ordering and physical-time checks for the pendulum task."""

import _bootstrap  # centralized package paths for direct and discovery runs
import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl"))
from clarity.pendulum.tracking_reward import PendulumTrackingReward
from continuous_training_modes import TRAINING_MODES


class PendulumRewardTests(unittest.TestCase):
    def setUp(self):
        self.reward = PendulumTrackingReward()
        self.pass_mode, self.penalty_mode = [m for m in TRAINING_MODES if m.use_shield]

    def evaluate(self, mode, state, executed, correction, **kwargs):
        if mode.use_shield and mode.credit_action == "proposal":
            kwargs.setdefault("proposed", executed)
            kwargs.setdefault("proposal_state", state)
            kwargs.setdefault("proposal_unsafe", kwargs.get("failed", False))
        return self.reward.evaluate(mode, state, executed, correction, **kwargs)

    def state(self, error=0., alpha=0., w=0., q=0.):
        return {"system::plant::armAngleRadians": error,
                "system::controller::targetArmAngleRadians": 0.,
                "system::plant::pendulumAngleFromUprightRadians": alpha,
                "system::plant::armAngularVelocityRadiansPerSecond": w,
                "system::plant::pendulumAngularVelocityRadiansPerSecond": q}

    def test_actual_published_quadratic_cost(self):
        reward, parts = self.evaluate(self.pass_mode, self.state(1., .1, .2, .3), 2., 0.)
        expected = -.01*self.reward.reward_scale*(15+4*.1**2+.5*.2**2+.2*.3**2+2**2)/(15*(math.pi/2)**2)
        self.assertAlmostEqual(reward, expected)
        self.assertAlmostEqual(sum(parts.values()), reward)

    def test_more_tracking_error_always_costs_more_and_extra_turns_are_not_free(self):
        rewards = [self.evaluate(self.pass_mode, self.state(math.radians(e)), 0., 0.)[0]
                   for e in [0, 1, 90, 360, 500]]
        self.assertEqual(rewards[0], 0.)
        self.assertTrue(all(a > b for a, b in zip(rewards, rewards[1:])))

    def test_both_shielded_modes_penalize_overrides(self):
        for mode in (self.pass_mode, self.penalty_mode):
            ordinary = self.evaluate(mode, self.state(1.), 1., 0.)[0]
            previous = ordinary
            for correction in (1., 10., 100.):
                corrected, parts = self.evaluate(mode, self.state(1.), 1., correction)
                self.assertLess(corrected, previous)
                self.assertLess(parts["proposal_correction"], 0.)
                previous = corrected

    def test_penalty_adds_to_same_tracking_cost_and_is_small_bounded(self):
        base = self.evaluate(self.pass_mode, self.state(1.), 1., 0.)[0]
        cap = self.reward.report()["maximum_correction_penalty_per_step"]
        for correction in [0., 1., 10., 1e9]:
            actual, parts = self.evaluate(self.penalty_mode, self.state(1.), 1., correction)
            self.assertAlmostEqual(actual-parts["proposal_correction"], base)
            self.assertLessEqual(actual, base)
            self.assertGreaterEqual(actual, base-cap)
        self.assertLess(cap, .001)

    def test_rates_and_effort_are_penalized_at_target(self):
        for z, u in [(self.state(w=1.), 0.), (self.state(q=1.), 0.),
                     (self.state(alpha=.1), 0.), (self.state(), 1.)]:
            self.assertLess(self.evaluate(self.pass_mode, z, u, 0.)[0], 0.)

    def test_time_scaling_preserves_cost_discount_and_trace(self):
        half = PendulumTrackingReward(dt=.005)
        z = self.state(1.)
        self.assertEqual(self.evaluate(self.pass_mode, z, 0., 0.)[0],
                         2*half.evaluate(self.pass_mode, z, 0., 0.)[0])
        settings = self.reward.ppo_settings
        self.assertAlmostEqual(settings["gamma"]**300, math.exp(-1))
        self.assertAlmostEqual((settings["gamma"]*settings["lam"])**50, math.exp(-1))
        self.assertAlmostEqual(half.ppo_settings["gamma"]**2, settings["gamma"])

    def test_nonfinite_and_bad_horizons_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate(self.pass_mode, self.state(math.nan), 0., 0.)
        with self.assertRaises(ValueError):
            PendulumTrackingReward(trace_seconds=4.)

    def test_global_gain_preserves_objective_and_penalty_balance(self):
        unscaled = PendulumTrackingReward(reward_scale=1.)
        for mode in [self.pass_mode, self.penalty_mode]:
            scaled, a = self.evaluate(mode, self.state(1., .1, .2, .3), 2., 3.)
            original, b = unscaled.evaluate(mode, self.state(1., .1, .2, .3), 2., 3.,
                **(dict(proposed=2., proposal_state=self.state(1., .1, .2, .3), proposal_unsafe=False)
                   if mode.credit_action == 'proposal' else {}))
            self.assertAlmostEqual(scaled, original*.01)
            for key in a:
                self.assertAlmostEqual(a[key], b[key]*.01)

    def test_actual_failure_adds_terminal_cost_in_both_credit_modes(self):
        for mode in TRAINING_MODES:
            base,_=self.evaluate(mode,self.state(1.),1.,0.)
            failed,parts=self.evaluate(mode,self.state(1.),1.,0.,failed=True)
            self.assertAlmostEqual(failed,base-self.reward.failure_cost)
            self.assertAlmostEqual(parts['safety_failure'],-.03)
        # This is a one-time terminal cost, not another per-step rate.
        half=PendulumTrackingReward(dt=.005)
        self.assertEqual(half.failure_cost,self.reward.failure_cost)

    def test_rejected_proposal_has_large_safety_cost_only_in_proposal_mode(self):
        actual = self.state()
        executed, a = self.evaluate(self.pass_mode, actual, 0., 10.)
        proposal, b = self.evaluate(self.penalty_mode, actual, 0., 10.,
            proposed=10., proposal_state=self.state(w=1.39, q=1.37), proposal_unsafe=True)
        self.assertEqual(a['safety_failure'], 0.)
        self.assertEqual(b['safety_failure'], -.03)
        self.assertEqual(a['proposal_correction'], b['proposal_correction'])
        cap = self.reward.report()['maximum_correction_penalty_per_step']
        self.assertGreater(.03 / cap, 1000.)
        self.assertLess(proposal, executed-.03)
        self.assertAlmostEqual(b['proposed_voltage'], -self.reward.reward_scale*self.reward.dt/self.reward.normalization*100)
        self.assertLess(b['armAngularVelocityRadiansPerSecond'], 0.)   # each state's term is named by its SysML state

    def test_safe_unchanged_action_has_same_reward_in_both_modes(self):
        state = self.state(.3, .1, .2, .4)
        a, _ = self.evaluate(self.pass_mode, state, 2., 0.)
        b, _ = self.evaluate(self.penalty_mode, state, 2., 0.,
            proposed=2., proposal_state=state, proposal_unsafe=False)
        self.assertEqual(a, b)

    def test_proposal_transition_uses_raw_voltage_without_mutating_actual(self):
        actual = self.state(w=.5, q=.7)
        p = 'system::plant::'
        coefficients = {'armAccelerationFromPendulum': -41.6, 'armAccelerationFromArmRate': -4.16,
                        'armAccelerationFromPendulumRate': 1.37, 'armAccelerationFromVoltage': 13.9,
                        'pendulumAccelerationFromPendulum': 72.4, 'pendulumAccelerationFromArmRate': -4.11,
                        'pendulumAccelerationFromPendulumRate': -2.4, 'pendulumAccelerationFromVoltage': 13.7}
        actual.update({p+'stepDurationSeconds': .01, **{p+k: v for k, v in coefficients.items()}})
        predicted = self.reward.proposal_state(actual, 12., 2.)
        # Exact held-input effect of the 10 V difference: (integral e^(As) ds) B.
        from scipy.linalg import expm
        c = coefficients
        A = np.array([[0, 0, 1, 0], [0, 0, 0, 1],
                      [0, c['armAccelerationFromPendulum'], c['armAccelerationFromArmRate'], c['armAccelerationFromPendulumRate']],
                      [0, c['pendulumAccelerationFromPendulum'], c['pendulumAccelerationFromArmRate'], c['pendulumAccelerationFromPendulumRate']]])
        B = np.array([0, 0, c['armAccelerationFromVoltage'], c['pendulumAccelerationFromVoltage']])
        shift = expm(np.block([[A, B[:, None]], [np.zeros((1, 5))]])*.01)[:4, 4]*10.
        keys = ('armAngleRadians', 'pendulumAngleFromUprightRadians',
                'armAngularVelocityRadiansPerSecond', 'pendulumAngularVelocityRadiansPerSecond')
        for key, delta in zip(keys, shift):
            self.assertAlmostEqual(predicted[p+key], actual[p+key]+delta)
        self.assertEqual(actual[p+'armAngularVelocityRadiansPerSecond'], .5)

    def test_missing_proposal_credit_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.reward.evaluate(self.penalty_mode, self.state(), 0., 1.)

    def test_failure_at_any_time_in_three_seconds_ranks_below_successful_reference(self):
        # Every running reward is nonpositive. Even with zero running costs,
        # the latest discounted failure cost is below the measured successful
        # +/-90-degree reference return. Earlier failures cost more.
        latest=-self.reward.failure_cost*self.reward.ppo_settings['gamma']**299
        self.assertLess(latest,-.0046792982931301895)


if __name__ == "__main__":
    unittest.main()

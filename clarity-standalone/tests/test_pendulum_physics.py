"""The SysML source runtime moves the pendulum exactly as PendulumPhysics says, and a forged reading
reaches the controller without touching the plant."""
import _bootstrap
import unittest

import numpy as np

from clarity.paths import ROOT
from clarity.pendulum.residual_detector import PendulumPhysics


class PendulumPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.physics = PendulumPhysics.from_sysml()

    def test_source_runtime_transition_and_sensor_injection(self):
        from clarity.numpy_backend.faithful import FaithfulPPO
        from clarity.numpy_backend.runtime_adapters import PendulumAdapter
        from clarity.pendulum.experiment_policy import policies
        backend, metadata = FaithfulPPO.load(policies("pendulum") / "pendulum-45.npz")
        adapter = PendulumAdapter('pendulum', 45, 500, metadata)
        env = adapter.environment(8, False, "evaluation")
        state_names = ("armAngleRadians", "pendulumAngleFromUprightRadians",
                       "armAngularVelocityRadiansPerSecond", "pendulumAngularVelocityRadiansPerSecond")
        try:
            env.reset()
            before = env.process_state
            correct = env.raw_model_inputs
            forged = dict(correct); forged['pendulumAngleFromUprightRadians'] += 0.02   # a bias on the pendulum angle
            self.assertEqual(before, env.process_state)
            self.assertEqual(correct, env.raw_model_inputs)
            clean_action = float(backend.forward(env._state_to_obs(correct)[None])[0][0, 0])
            forged_action = float(backend.forward(env._state_to_obs(forged)[None])[0][0, 0])
            self.assertNotEqual(clean_action, forged_action)
            x = np.array([before["system::plant::" + key] for key in state_names])
            selected, _, _ = adapter.shield.select_for_env(forged_action, env)
            env.step([selected])
            after = env.process_state
            following = np.array([after["system::plant::" + key] for key in state_names])
            executed = after["system::amplifier::executedVoltage"]
            np.testing.assert_allclose(following, self.physics.transition @ x + self.physics.control * executed,
                                       atol=1e-13, rtol=1e-13)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()

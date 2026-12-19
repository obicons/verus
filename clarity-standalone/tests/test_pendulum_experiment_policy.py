import _bootstrap
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from clarity.paths import ROOT
from clarity.pendulum.experiment_policy import load_controller


class ControllerProvenanceTests(unittest.TestCase):
    def test_episode_label_without_optimizer_updates_is_rejected(self):
        backend=SimpleNamespace(updates=0,optimizer=SimpleNamespace(steps=0))
        metadata=dict(model='pendulum',training_episodes=500)
        with patch.dict(os.environ,{'CLARITY_PENDULUM_REQUIRE_PPO':'1'}),patch(
                'clarity.pendulum.experiment_policy.FaithfulPPO.load',return_value=(backend,metadata)):
            with self.assertRaises(ValueError):load_controller(Path('unused.npz'))

    def test_accepts_only_checkpoint_with_recorded_learning(self):
        backend=SimpleNamespace(updates=500,optimizer=SimpleNamespace(steps=1200))
        metadata=dict(model='pendulum',training_episodes=500)
        with patch.dict(os.environ,{'CLARITY_PENDULUM_REQUIRE_PPO':'1'}),patch(
                'clarity.pendulum.experiment_policy.FaithfulPPO.load',return_value=(backend,metadata)):
            self.assertEqual(load_controller(Path('unused.npz')),(backend,metadata))

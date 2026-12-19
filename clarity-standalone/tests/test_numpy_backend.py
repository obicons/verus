import importlib.abc
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from clarity.numpy_backend import (Adam, Episode, GaussianActorCritic, HeldGaussianNoise,
                       PPO, PPOConfig, RolloutBatch, gae, gaussian_log_prob)


class BackendTests(unittest.TestCase):
    def policy_batch(self, transform="identity", dtype="float64", extra_critic=False):
        rng = np.random.default_rng(15)
        obs_dim = 5 if transform == "anchored" else 3
        anchor = None
        if transform == "anchored":
            anchor = np.zeros((5, 5)); anchor[0, 4] = .7; anchor[4, 4] = 1.
        p = GaussianActorCritic(obs_dim, 2, (4, 3), critic_obs_dim=obs_dim+2 if extra_critic else obs_dim,
                               initial_std=.6, mean_transform=transform,
                               mean_scale=2., anchor_matrix=anchor, dtype=dtype, seed=19)
        obs = rng.normal(size=(6, obs_dim))
        critic_obs = rng.normal(size=(6, obs_dim+2)) if extra_critic else None
        mean, logstd, values = p.forward(obs, critic_obs)
        actions = mean + rng.normal(size=mean.shape)*.5
        # Exercise both clipped plateaus, both live sides, and mixed signs.
        ratios = np.array([1.4, .6, .6, 1.4, 1.03, .97])
        old = gaussian_log_prob(actions, mean, logstd)-np.log(ratios)
        batch = RolloutBatch(obs, actions, old, np.array([1., -1., 2., -2., .4, -.3]),
                             values+np.array([.1, -.2, .4, .3, -.5, .8]), critic_obs)
        return p, batch

    def test_all_parameter_gradients(self):
        worst = 0.
        for transform in ("identity", "tanh", "anchored"):
            for normalization in ("none", "standard", "rms"):
                with self.subTest(transform=transform, normalization=normalization):
                    p, batch = self.policy_batch(transform, extra_critic=True)
                    p.value_scale = 2.7
                    trainer = PPO(p, PPOConfig(entropy_coefficient=.013,
                                              advantage_normalization=normalization))
                    _, gradients, _ = trainer.loss_and_gradients(batch)
                    for name, parameter in p.parameters().items():
                        numeric = np.empty_like(parameter)
                        for ix in np.ndindex(parameter.shape):
                            original = parameter[ix]
                            parameter[ix] = original+1e-6
                            plus = trainer.loss_and_gradients(batch)[0]
                            parameter[ix] = original-1e-6
                            minus = trainer.loss_and_gradients(batch)[0]
                            parameter[ix] = original
                            numeric[ix] = (plus-minus)/2e-6
                        worst = max(worst, float(np.max(np.abs(numeric-gradients[name]))))
                        np.testing.assert_allclose(gradients[name], numeric, atol=2e-8, rtol=2e-5,
                                                   err_msg=f"{transform}/{normalization}/{name}")
        print(f"finite_difference_max_absolute_error={worst:.3g}", flush=True)

    def test_clipping_direction(self):
        for advantage, ratio, live in [(1., 1.4, False), (-1., .6, False),
                                       (1., .6, True), (-1., 1.4, True)]:
            p = GaussianActorCritic(1, hidden_sizes=(), initial_std=1., dtype="float64")
            obs, actions = np.ones((1, 1)), np.ones((1, 1))
            mean, std, values = p.forward(obs)
            old = gaussian_log_prob(actions, mean, std)-np.log(ratio)
            batch = RolloutBatch(obs, actions, old, np.array([advantage]), values)
            t = PPO(p, PPOConfig(value_coefficient=0., advantage_normalization="none"))
            _, gradient, _ = t.loss_and_gradients(batch)
            derivative = gradient["actor.0.bias"][0]
            if live:
                self.assertGreater(abs(derivative), .01)
                self.assertEqual(np.sign(derivative), -np.sign(advantage))
            else:
                self.assertEqual(derivative, 0.)

    def test_log_std_clamp_derivative(self):
        p, batch = self.policy_batch()
        p.log_std[:] = [-6., 3.]
        _, gradient, _ = PPO(p).loss_and_gradients(batch)
        np.testing.assert_array_equal(gradient["log_std"], [0., 0.])

    def test_anchor_zero_and_bias_cancellation(self):
        p, batch = self.policy_batch("anchored")
        obs = batch.observations @ p.anchor_matrix.T
        mean, _, _ = p.forward(obs)
        np.testing.assert_array_equal(mean, np.zeros_like(mean))
        _, gradients, _ = PPO(p).loss_and_gradients(batch)
        np.testing.assert_array_equal(gradients["actor.2.bias"], [0., 0.])

    def test_gae_terminal_and_truncation(self):
        # Explicit delta recurrence, independently of the stable return formula.
        rewards, values, done = np.array([1., 2., 3.]), np.array([.2, .4, .8]), np.array([0, 0, 1])
        for gamma, lam in [(1., 1.), (.9, .8), (0., 0.)]:
            for terminal in (False, True):
                done[-1] = terminal
                boot = 1.7
                expected = np.zeros(3); carry = 0.
                for i in reversed(range(3)):
                    following = boot if i == 2 else values[i+1]
                    delta = rewards[i]+gamma*following*(not done[i])-values[i]
                    carry = delta+gamma*lam*(not done[i])*carry
                    expected[i] = carry
                a, ret = gae(rewards, values, done, gamma, lam, boot)
                np.testing.assert_allclose(a, expected, atol=1e-14)
                np.testing.assert_allclose(ret, expected+values, atol=1e-14)

    def test_large_values_do_not_erase_terminal_reward(self):
        a, returns = gae([1., 1.], [1e30, 1e30], [False, True], 1., 1.)
        np.testing.assert_array_equal(returns, [2., 1.])

    def test_episode_boundaries_no_leakage_or_padding(self):
        def episode(rewards, terminal=True, boot=None):
            n = len(rewards)
            return Episode(np.zeros((n, 1)), np.zeros((n, 1)), np.array(rewards), np.zeros(n),
                           np.zeros(n), np.array([False]*(n-1)+[terminal]), bootstrap_value=boot)
        batch = RolloutBatch.from_episodes([episode([1., 2.]), episode([30.])], 1., 1.)
        np.testing.assert_array_equal(batch.returns, [3., 2., 30.])
        self.assertEqual(len(batch.actions), 3)
        with self.assertRaises(ValueError):
            RolloutBatch.from_episodes([episode([1.], False)], 1., 1.)
        truncated = RolloutBatch.from_episodes([episode([1.], False, 4.)], .5, 1.)
        np.testing.assert_array_equal(truncated.returns, [3.])

    def test_adam_against_scalar_recurrence(self):
        params = {"x": np.array([1., -2.])}
        adam = Adam(params, epsilon=1e-5)
        expected, m, v = [1., -2.], [0., 0.], [0., 0.]
        for step, grad in enumerate(([.3, -.2], [-.7, .4], [.1, .9]), 1):
            adam.step(params, {"x": np.array(grad)}, {"x": .003})
            for i in range(2):
                m[i] = .9*m[i]+.1*grad[i]
                v[i] = .999*v[i]+.001*grad[i]**2
                expected[i] -= .003*(m[i]/(1-.9**step))/((v[i]/(1-.999**step))**.5+1e-5)
            np.testing.assert_allclose(params["x"], expected, atol=1e-14)

    def test_held_noise_active_slots_and_reset(self):
        noise = HeldGaussianNoise(3, hold_steps=3, seed=1)
        a = noise.sample(); b = noise.sample([True, False, True]); c = noise.sample()
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)
        d = noise.sample()
        self.assertNotEqual(d[0, 0], a[0, 0])
        self.assertEqual(d[1, 0], a[1, 0])
        noise.reset([1]); e = noise.sample()
        self.assertNotEqual(e[1, 0], d[1, 0])

    def test_raw_samples_are_scored_before_actuator_clipping(self):
        p = GaussianActorCritic(2, initial_std=2., seed=5)
        actions, logp, values = p.act(np.ones((20, 2)), np.random.default_rng(1))
        self.assertTrue((abs(actions) > 1.).any())
        mean, log_std, _ = p.forward(np.ones((20, 2)))
        np.testing.assert_array_equal(logp, gaussian_log_prob(actions, mean, log_std))

    def test_value_scale_preserves_predictions_and_adam_units(self):
        p, batch = self.policy_batch()
        trainer = PPO(p, PPOConfig(value_normalization=True))
        before = p.forward(batch.observations)[2]
        for state in trainer.optimizer.m.values(): state.fill(2.)
        for state in trainer.optimizer.v.values(): state.fill(3.)
        trainer._update_value_scale(np.array([30., 40.]))
        np.testing.assert_allclose(p.forward(batch.observations)[2], before, atol=1e-14)
        self.assertEqual(p.value_sample_count, 2)
        scale = np.sqrt(1250.)
        np.testing.assert_allclose(trainer.optimizer.m["critic.2.bias"], 2/scale)
        np.testing.assert_allclose(trainer.optimizer.v["critic.2.bias"], 3/scale**2)

    def test_gradient_clipping_and_separate_learning_rates(self):
        p, batch = self.policy_batch()
        trainer = PPO(p, PPOConfig(epochs=1, minibatch_size=None, target_kl=None,
                                  actor_lr=0., exploration_lr=0., critic_lr=.001,
                                  max_grad_norm=1e-5))
        before = {k: v.copy() for k, v in p.parameters().items()}
        result = trainer.update(batch)
        self.assertGreater(result["minibatches"][0]["gradient_norm"], 1e-5)
        for name, value in p.parameters().items():
            if not name.startswith("critic."):
                np.testing.assert_array_equal(value, before[name])
        self.assertGreater(sum(np.linalg.norm(v-before[k]) for k, v in p.parameters().items()), 0.)

    def test_kl_stops_before_offending_update(self):
        p, batch = self.policy_batch()
        batch.old_log_probs -= 5.
        before = {k: v.copy() for k, v in p.parameters().items()}
        result = PPO(p).update(batch)
        self.assertTrue(result["early_stop"])
        self.assertEqual(result["optimizer_steps"], 0)
        for k, v in p.parameters().items(): np.testing.assert_array_equal(v, before[k])

    def test_resume_exactly_including_rng_optimizer_value_scale_and_noise(self):
        for dtype in ("float32", "float64"):
            p, batch = self.policy_batch("anchored", dtype, True)
            trainer = PPO(p, PPOConfig(epochs=2, minibatch_size=4, target_kl=None,
                                      value_normalization=True), seed=8)
            trainer.update(batch)
            noise = HeldGaussianNoise(2, 2, 4, seed=9); noise.sample()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"learner.npz"
                trainer.save(path, metadata={"source_sha256": "example"}, noise=noise)
                restored, metadata, restored_noise = PPO.load(path)
            self.assertEqual(metadata["source_sha256"], "example")
            for _ in range(5):
                np.testing.assert_array_equal(noise.sample(), restored_noise.sample())
            a, b = trainer.update(batch), restored.update(batch)
            self.assertEqual(a, b)
            for k, value in p.parameters().items():
                np.testing.assert_array_equal(value, restored.policy.parameters()[k])
                np.testing.assert_array_equal(trainer.optimizer.m[k], restored.optimizer.m[k])
                np.testing.assert_array_equal(trainer.optimizer.v[k], restored.optimizer.v[k])

    def test_singleton_minibatch_is_finite(self):
        p, batch = self.policy_batch()
        result = PPO(p, PPOConfig(minibatch_size=1, epochs=1, target_kl=None)).update(batch)
        self.assertEqual(result["optimizer_steps"], len(batch.actions))

    def test_training_uses_no_torch_gym_or_sb3_imports(self):
        script = '''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'stable_baselines3', 'gym', 'gymnasium'}:
            raise RuntimeError('forbidden import: '+fullname)
sys.meta_path.insert(0, Block())
import numpy as np
from clarity.numpy_backend import GaussianActorCritic, PPO, PPOConfig, RolloutBatch
p=GaussianActorCritic(2)
x=np.ones((8,2)); actions, logp, values=p.act(x,np.random.default_rng(0))
batch=RolloutBatch(x,actions,logp,np.arange(8.),values+1.)
PPO(p,PPOConfig(epochs=1)).update(batch)
assert not any(k.split('.')[0] in {'torch','stable_baselines3','gym','gymnasium'} for k in sys.modules)
'''
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_invalid_batches_and_checkpoints_fail(self):
        with self.assertRaises(ValueError):
            RolloutBatch(np.zeros((3, 2)), np.zeros((2, 1)), np.zeros(3), np.zeros(3), np.zeros(3))
        with self.assertRaises(ValueError):
            PPOConfig(actor_lr=np.nan)
        p, batch = self.policy_batch()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bad.npz"
            PPO(p).save(path)
            with np.load(path) as saved:
                arrays = dict(saved)
            arrays["parameter/actor.0.weight"] = np.zeros((1, 1))
            with path.open("wb") as f: np.savez(f, **arrays)
            with self.assertRaises(ValueError): PPO.load(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)

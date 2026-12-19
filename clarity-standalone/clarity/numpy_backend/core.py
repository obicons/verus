"""Feedforward Gaussian PPO, with explicit NumPy derivatives and Adam.

Actions here are *policy samples*, before actuator clipping or shield projection.
Physical action maps, source rewards and task termination belong to the adapter.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


def _finite(value, name):
    array = np.asarray(value)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


class MLP:
    """Tanh hidden layers and a linear output; weights have [out, in] shape."""

    def __init__(self, sizes, rng, dtype=np.float32, output_gain=1.):
        self.sizes = tuple(int(n) for n in sizes)
        self.dtype = np.dtype(dtype)
        if len(self.sizes) < 2 or min(self.sizes) < 1:
            raise ValueError("positive input, hidden and output dimensions required")
        self.parameters = {}
        for i, (nin, nout) in enumerate(zip(self.sizes[:-1], self.sizes[1:])):
            # The same orthogonal initialization convention as the old trainers.
            raw = rng.normal(size=(max(nin, nout), min(nin, nout)))
            q, r = np.linalg.qr(raw)
            q *= np.where(np.diag(r) < 0, -1., 1.)
            if nout < nin:
                q = q.T
            gain = output_gain if i == len(self.sizes)-2 else np.sqrt(2.)
            self.parameters[f"{i}.weight"] = (q * gain).astype(self.dtype)
            self.parameters[f"{i}.bias"] = np.zeros(nout, dtype=self.dtype)

    def forward(self, observations, cache=False):
        x = np.asarray(observations, dtype=self.dtype)
        if x.ndim != 2 or x.shape[1] != self.sizes[0]:
            raise ValueError("MLP expects a [batch, input] array")
        history = [x]
        for i in range(len(self.sizes)-1):
            x = x @ self.parameters[f"{i}.weight"].T + self.parameters[f"{i}.bias"]
            if i < len(self.sizes)-2:
                x = np.tanh(x)
            history.append(x)
        return (x, history) if cache else x

    def backward(self, output_gradient, history):
        gradient = np.asarray(output_gradient, dtype=self.dtype)
        gradients = {}
        for i in reversed(range(len(self.sizes)-1)):
            if i < len(self.sizes)-2:
                gradient = gradient * (1.-history[i+1]**2)
            gradients[f"{i}.weight"] = gradient.T @ history[i]
            gradients[f"{i}.bias"] = gradient.sum(axis=0)
            gradient = gradient @ self.parameters[f"{i}.weight"]
        return gradients


class GaussianActorCritic:
    """Independent actor/critic MLPs, optional bounded or anchored mean.

    An anchor matrix maps actor observations to the existing pendulum reference
    observation. Both actor evaluations contribute to the derivative.
    Value scaling is scale-only PopArt; forward values remain in source units.
    """

    def __init__(self, obs_dim, action_dim=1, hidden_sizes=(64, 64), *,
                 critic_obs_dim=None, critic_hidden_sizes=None, initial_std=.03,
                 mean_transform="identity", mean_scale=1., anchor_matrix=None,
                 log_std_bounds=(-5., 2.), dtype="float32", seed=0,
                 action_coordinates="policy_sample", observation_coordinates="adapter"):
        critic_obs_dim = obs_dim if critic_obs_dim is None else critic_obs_dim
        critic_hidden_sizes = hidden_sizes if critic_hidden_sizes is None else critic_hidden_sizes
        if np.dtype(dtype) not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("only float32 and float64 are supported")
        if mean_transform not in ("identity", "tanh", "anchored"):
            raise ValueError("unknown mean transform")
        if not np.isfinite(mean_scale) or mean_scale <= 0:
            raise ValueError("positive finite mean_scale required")
        if log_std_bounds is not None:
            lo, hi = log_std_bounds
            if not np.isfinite([lo, hi]).all() or lo >= hi:
                raise ValueError("invalid log standard deviation bounds")
        std = np.broadcast_to(np.asarray(initial_std, dtype=float), (action_dim,))
        if not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError("positive finite exploration scale required")
        self.dtype = np.dtype(dtype)
        self.anchor_matrix = None
        if mean_transform == "anchored":
            self.anchor_matrix = _finite(anchor_matrix, "anchor_matrix").astype(self.dtype)
            if self.anchor_matrix.shape != (obs_dim, obs_dim):
                raise ValueError("anchor matrix must map actor observations to actor observations")
        elif anchor_matrix is not None:
            raise ValueError("anchor matrix requires the anchored mean transform")
        self.spec = dict(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=list(hidden_sizes),
                         critic_obs_dim=critic_obs_dim, critic_hidden_sizes=list(critic_hidden_sizes),
                         initial_std=std.tolist(), mean_transform=mean_transform,
                         mean_scale=float(mean_scale),
                         anchor_matrix=None if self.anchor_matrix is None else self.anchor_matrix.tolist(),
                         log_std_bounds=None if log_std_bounds is None else list(log_std_bounds), dtype=self.dtype.name,
                         action_coordinates=action_coordinates,
                         observation_coordinates=observation_coordinates)
        rng = np.random.default_rng(seed)
        self.actor = MLP((obs_dim, *hidden_sizes, action_dim), rng, self.dtype, .01)
        self.critic = MLP((critic_obs_dim, *critic_hidden_sizes, 1), rng, self.dtype, 1.)
        self.log_std = np.log(std).astype(self.dtype)
        self.value_scale = 1.
        self.value_sample_count = 0
        self.value_mean_square = 0.

    def parameters(self):
        return {**{f"actor.{k}": v for k, v in self.actor.parameters.items()},
                **{f"critic.{k}": v for k, v in self.critic.parameters.items()},
                "log_std": self.log_std}

    def forward(self, observations, critic_observations=None, cache=False):
        observations = _finite(observations, "observations").astype(self.dtype, copy=False)
        critic_observations = observations if critic_observations is None else critic_observations
        critic_observations = _finite(critic_observations, "critic_observations")
        if len(observations) != len(critic_observations):
            raise ValueError("actor/critic batch lengths differ")
        raw, actor_cache = self.actor.forward(observations, cache=True)
        reference_cache = None
        transform = self.spec["mean_transform"]
        if transform == "tanh":
            transformed = np.tanh(raw)
        elif transform == "anchored":
            reference, reference_cache = self.actor.forward(observations @ self.anchor_matrix.T, cache=True)
            transformed = raw-reference
        else:
            transformed = raw
        mean = self.spec["mean_scale"] * transformed
        values, critic_cache = self.critic.forward(critic_observations, cache=True)
        values = values[:, 0] * self.value_scale
        bounds=self.spec["log_std_bounds"]
        log_std = self.log_std if bounds is None else np.clip(self.log_std, *bounds)
        if cache:
            return mean, log_std, values, (actor_cache, reference_cache, critic_cache, transformed)
        return mean, log_std, values

    def backward(self, dmean, dlog_std, dvalues, cache):
        actor_cache, reference_cache, critic_cache, transformed = cache
        gradient = dmean * self.spec["mean_scale"]
        if self.spec["mean_transform"] == "tanh":
            gradient = gradient * (1.-transformed**2)
        actor_grads = self.actor.backward(gradient, actor_cache)
        if reference_cache is not None:
            reference_grads = self.actor.backward(-gradient, reference_cache)
            actor_grads = {k: v+reference_grads[k] for k, v in actor_grads.items()}
        bounds=self.spec["log_std_bounds"]
        std_gradient = dlog_std if bounds is None else dlog_std * ((self.log_std >= bounds[0]) & (self.log_std <= bounds[1]))
        critic_grads = self.critic.backward((dvalues*self.value_scale)[:, None], critic_cache)
        return {**{f"actor.{k}": v for k, v in actor_grads.items()},
                **{f"critic.{k}": v for k, v in critic_grads.items()},
                "log_std": np.asarray(std_gradient, dtype=self.dtype)}

    def act(self, observations, rng, critic_observations=None, *, noise=None, deterministic=False):
        mean, log_std, values = self.forward(observations, critic_observations)
        if deterministic:
            actions = mean.copy()
        else:
            z = rng.normal(size=mean.shape) if noise is None else np.asarray(noise)
            if z.shape != mean.shape:
                raise ValueError("noise must match [batch, action] shape")
            actions = (mean + np.exp(log_std)*z).astype(self.dtype)
        return actions, gaussian_log_prob(actions, mean, log_std), values


def gaussian_log_prob(actions, mean, log_std):
    return (-.5*((actions-mean)*np.exp(-log_std))**2-log_std-.5*np.log(2*np.pi)).sum(axis=-1)


class HeldGaussianNoise:
    """Per-environment standard Gaussian draws held across decision intervals.

    Reset a slot on every new episode. Inactive slots do not advance their clock.
    This owns exploration state, never recurrent neural-network state.
    """

    def __init__(self, environments, actions=1, hold_steps=1, seed=0):
        if min(environments, actions, hold_steps) < 1:
            raise ValueError("positive noise dimensions and hold duration required")
        self.hold_steps = int(hold_steps)
        self.rng = np.random.default_rng(seed)
        self.noise = np.zeros((environments, actions))
        self.age = np.full(environments, self.hold_steps, dtype=np.int64)

    def reset(self, indices):
        self.age[np.asarray(indices, dtype=int)] = self.hold_steps

    def sample(self, active=None):
        active = np.ones(len(self.age), dtype=bool) if active is None else np.asarray(active, dtype=bool)
        if active.shape != self.age.shape:
            raise ValueError("active mask has wrong shape")
        indices = np.flatnonzero(active & (self.age >= self.hold_steps))
        self.noise[indices] = self.rng.normal(size=(len(indices), self.noise.shape[1]))
        self.age[indices] = 0
        self.age[active] += 1
        return self.noise.copy()


def gae(rewards, values, terminals, gamma, lam, bootstrap_value=0.):
    """Episode-local lambda returns; true terminals suppress bootstrapping."""
    rewards = _finite(rewards, "rewards").astype(np.float64)
    values = _finite(values, "values").astype(np.float64)
    terminals = np.asarray(terminals, dtype=bool)
    if rewards.ndim != 1 or rewards.shape != values.shape or rewards.shape != terminals.shape:
        raise ValueError("GAE requires equal one-dimensional arrays")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1 or not np.isfinite(bootstrap_value):
        raise ValueError("invalid discount, lambda or bootstrap")
    returns = np.empty_like(rewards)
    carry = following = float(bootstrap_value)
    for t in reversed(range(len(rewards))):
        carry = rewards[t] if terminals[t] else rewards[t]+gamma*((1-lam)*following+lam*carry)
        returns[t] = carry
        following = values[t]
    return returns-values, returns


@dataclass
class Episode:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    values: np.ndarray
    log_probs: np.ndarray
    terminals: np.ndarray
    critic_observations: np.ndarray | None = None
    bootstrap_value: float | None = None


@dataclass
class RolloutBatch:
    observations: np.ndarray
    actions: np.ndarray
    old_log_probs: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    critic_observations: np.ndarray | None = None

    def __post_init__(self):
        for name in ("observations", "actions", "old_log_probs", "advantages", "returns"):
            setattr(self, name, _finite(getattr(self, name), name))
        if self.critic_observations is not None:
            self.critic_observations = _finite(self.critic_observations, "critic_observations")
        n = len(self.observations)
        if n < 1 or self.observations.ndim != 2 or self.actions.ndim != 2:
            raise ValueError("nonempty [batch, feature/action] arrays required")
        if self.actions.shape[0] != n or any(getattr(self, k).shape != (n,) for k in
                                            ("old_log_probs", "advantages", "returns")):
            raise ValueError("rollout array shapes disagree")
        if self.critic_observations is not None and (self.critic_observations.ndim != 2 or
                                                     len(self.critic_observations) != n):
            raise ValueError("invalid critic observations")

    @classmethod
    def from_episodes(cls, episodes, gamma, lam):
        rows = []
        for ep in episodes:
            terminal = np.asarray(ep.terminals, dtype=bool)
            if terminal.ndim != 1 or len(terminal) == 0 or terminal[:-1].any():
                raise ValueError("each Episode must contain exactly one nonempty trajectory")
            if not terminal[-1] and ep.bootstrap_value is None:
                raise ValueError("a truncated trajectory requires an explicit bootstrap value")
            if len(ep.observations) != len(terminal):
                raise ValueError("episode observation length differs from reward length")
            advantages, returns = gae(ep.rewards, ep.values, terminal, gamma, lam,
                                      0. if terminal[-1] else ep.bootstrap_value)
            rows.append(cls(ep.observations, ep.actions, ep.log_probs, advantages, returns,
                            ep.critic_observations))
        if not rows:
            raise ValueError("at least one complete or explicitly bootstrapped episode required")
        if any((r.critic_observations is None) != (rows[0].critic_observations is None) for r in rows):
            raise ValueError("all episodes must use the same critic interface")
        return cls(*(np.concatenate([getattr(r, name) for r in rows]) for name in
                     ("observations", "actions", "old_log_probs", "advantages", "returns")),
                   critic_observations=None if rows[0].critic_observations is None else
                   np.concatenate([r.critic_observations for r in rows]))


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = .9999
    gae_lambda: float = .9999
    actor_lr: float = 1e-5
    critic_lr: float = 3e-4
    exploration_lr: float = 3e-5
    epochs: int = 5
    minibatch_size: int | None = 1000
    clip: float = .1
    entropy_coefficient: float = 0.
    value_coefficient: float = .5
    max_grad_norm: float = .5
    target_kl: float | None = .02
    advantage_normalization: str = "standard"
    normalization_scope: str = "minibatch"
    std_ddof: int = 1
    value_normalization: bool = False
    adam_beta1: float = .9
    adam_beta2: float = .999
    adam_epsilon: float = 1e-5

    def __post_init__(self):
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("discount and lambda must be in [0, 1]")
        rates = (self.actor_lr, self.critic_lr, self.exploration_lr)
        if not np.isfinite(rates).all() or min(rates) < 0:
            raise ValueError("finite nonnegative learning rates required")
        if self.epochs < 1 or (self.minibatch_size is not None and self.minibatch_size < 1):
            raise ValueError("positive epochs and minibatch size required")
        if self.advantage_normalization not in ("standard", "rms", "none"):
            raise ValueError("unknown advantage normalization")
        if self.normalization_scope not in ("batch", "minibatch") or self.std_ddof not in (0, 1):
            raise ValueError("invalid advantage normalization settings")
        if not 0 < self.clip < 1 or not np.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("invalid PPO clip or gradient norm")
        if not np.isfinite([self.entropy_coefficient, self.value_coefficient]).all() or min(
                self.entropy_coefficient, self.value_coefficient) < 0:
            raise ValueError("invalid loss weights")
        if self.target_kl is not None and (not np.isfinite(self.target_kl) or self.target_kl <= 0):
            raise ValueError("positive finite KL target required")
        if not 0 <= self.adam_beta1 < 1 or not 0 <= self.adam_beta2 < 1 or not (
                np.isfinite(self.adam_epsilon) and self.adam_epsilon > 0):
            raise ValueError("invalid Adam settings")


class Adam:
    def __init__(self, parameters, beta1=.9, beta2=.999, epsilon=1e-5):
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self.steps = 0
        self.m = {k: np.zeros_like(v) for k, v in parameters.items()}
        self.v = {k: np.zeros_like(v) for k, v in parameters.items()}

    def step(self, parameters, gradients, rates):
        if parameters.keys() != gradients.keys() or parameters.keys() != rates.keys():
            raise ValueError("parameter, gradient and rate names must agree")
        for key, value in parameters.items():
            if gradients[key].shape != value.shape:
                raise ValueError(f"gradient shape mismatch: {key}")
            _finite(gradients[key], f"gradient {key}")
        self.steps += 1
        for k, parameter in parameters.items():
            gradient = gradients[k]
            self.m[k] *= self.beta1
            self.m[k] += (1-self.beta1)*gradient
            self.v[k] *= self.beta2
            self.v[k] += (1-self.beta2)*gradient**2
            corrected_m = self.m[k]/(1-self.beta1**self.steps)
            corrected_v = self.v[k]/(1-self.beta2**self.steps)
            parameter -= rates[k]*corrected_m/(np.sqrt(corrected_v)+self.epsilon)
            _finite(parameter, f"updated parameter {k}")


def normalize_advantages(advantages, mode="standard", ddof=1):
    a = np.asarray(advantages, dtype=np.float64)
    if mode == "standard" and len(a) > 1:
        return (a-a.mean())/(a.std(ddof=ddof)+1e-8)
    if mode == "rms":
        return a/(np.sqrt(np.mean(a*a))+1e-8)
    return a.copy()


class PPO:
    def __init__(self, policy, config=None, seed=0):
        self.policy = policy
        self.config = PPOConfig() if config is None else config
        c = self.config
        self.optimizer = Adam(policy.parameters(), c.adam_beta1, c.adam_beta2, c.adam_epsilon)
        self.rng = np.random.default_rng(seed)
        self.updates = 0

    def loss_and_gradients(self, batch, indices=None, advantages=None):
        """Side-effect-free PPO objective and its explicit parameter derivatives."""
        c, p = self.config, self.policy
        ix = np.arange(len(batch.actions)) if indices is None else np.asarray(indices)
        obs, actions = batch.observations[ix], batch.actions[ix]
        critic_obs = None if batch.critic_observations is None else batch.critic_observations[ix]
        mean, log_std, values, cache = p.forward(obs, critic_obs, cache=True)
        if actions.shape != mean.shape:
            raise ValueError("actions do not match policy dimensions")
        if advantages is None:
            if c.normalization_scope == "batch":
                advantages = normalize_advantages(batch.advantages, c.advantage_normalization, c.std_ddof)[ix]
            else:
                advantages = normalize_advantages(batch.advantages[ix], c.advantage_normalization, c.std_ddof)
        advantages = np.asarray(advantages, dtype=p.dtype)
        if advantages.shape != (len(ix),):
            raise ValueError("advantage shape mismatch")
        n = len(ix)
        old_log_probs = batch.old_log_probs[ix]
        log_probs = gaussian_log_prob(actions, mean, log_std)
        log_ratio = log_probs-old_log_probs
        with np.errstate(over="raise", invalid="raise"):
            ratio = np.exp(log_ratio)
        clipped = np.clip(ratio, 1-c.clip, 1+c.clip)
        first, second = ratio*advantages, clipped*advantages
        policy_loss = -np.minimum(first, second).mean()
        # On the clipped plateau the derivative is exactly zero, including
        # negative advantages below 1-clip. Unclipped sides retain their slope.
        live = ((advantages >= 0) & (ratio <= 1+c.clip)) | ((advantages < 0) & (ratio >= 1-c.clip))
        dlog_prob = -advantages*ratio*live/n
        inverse_var = np.exp(-2*log_std)
        residual = actions-mean
        dmean = dlog_prob[:, None]*residual*inverse_var
        dlog_std = (dlog_prob[:, None]*(residual**2*inverse_var-1)).sum(axis=0)
        entropy = float((log_std+.5*np.log(2*np.pi*np.e)).sum())
        dlog_std -= c.entropy_coefficient
        error = values-batch.returns[ix]
        value_loss = float(np.mean((error/p.value_scale)**2))
        dvalues = 2*c.value_coefficient*error/(n*p.value_scale**2)
        gradients = p.backward(dmean, dlog_std, dvalues, cache)
        total = float(policy_loss+c.value_coefficient*value_loss-c.entropy_coefficient*entropy)
        _finite(total, "PPO loss")
        for key, gradient in gradients.items():
            _finite(gradient, f"gradient {key}")
        metrics = dict(loss=total, policy_loss=float(policy_loss), value_loss=value_loss,
                       entropy=entropy, approximate_kl=float(np.mean(np.expm1(log_ratio)-log_ratio)),
                       clip_fraction=float(np.mean(np.abs(ratio-1) > c.clip)))
        return total, gradients, metrics

    def _update_value_scale(self, returns):
        p = self.policy
        square = float(np.mean(np.asarray(returns, dtype=np.float64)**2))
        count, n = p.value_sample_count, len(returns)
        mean_square = p.value_mean_square*(count/(count+n))+square*(n/(count+n))
        scale = max(1., float(np.sqrt(mean_square)))
        _finite(scale, "value scale")
        factor = p.value_scale/scale
        last = len(p.critic.sizes)-2
        for name in (f"{last}.weight", f"{last}.bias"):
            p.critic.parameters[name] *= factor
            key = f"critic.{name}"
            self.optimizer.m[key] *= factor
            self.optimizer.v[key] *= factor**2
        p.value_scale, p.value_mean_square, p.value_sample_count = scale, mean_square, count+n

    def update(self, batch, *, learning_rate_factor=1.):
        if not np.isfinite(learning_rate_factor) or learning_rate_factor < 0:
            raise ValueError("invalid learning rate factor")
        c, p = self.config, self.policy
        if c.value_normalization:
            self._update_value_scale(batch.returns)
        advantages = None
        if c.normalization_scope == "batch":
            advantages = normalize_advantages(batch.advantages, c.advantage_normalization, c.std_ddof)
        n = len(batch.actions)
        history, stopped = [], False
        parameters = p.parameters()
        rates = {k: learning_rate_factor*(c.actor_lr if k.startswith("actor.") else
                                          c.critic_lr if k.startswith("critic.") else c.exploration_lr)
                 for k in parameters}
        completed_epochs = 0
        for _ in range(c.epochs):
            indices = np.arange(n) if c.minibatch_size is None else self.rng.permutation(n)
            size = n if c.minibatch_size is None else c.minibatch_size
            for start in range(0, n, size):
                ix = indices[start:start+size]
                _, gradients, metrics = self.loss_and_gradients(batch, ix,
                                                               None if advantages is None else advantages[ix])
                # As in SB3, stop before applying the offending minibatch.
                if c.target_kl is not None and metrics["approximate_kl"] > 1.5*c.target_kl:
                    stopped = True
                    break
                norm = float(np.sqrt(sum(np.sum(g.astype(np.float64)**2) for g in gradients.values())))
                factor = min(1., c.max_grad_norm/(norm+1e-6))
                self.optimizer.step(parameters, {k: g*factor for k, g in gradients.items()}, rates)
                history.append(dict(metrics, gradient_norm=norm, transitions=len(ix)))
            if stopped:
                break
            completed_epochs += 1
        self.updates += 1
        return dict(update=self.updates, optimizer_steps=len(history), early_stop=stopped,
                    completed_epochs=completed_epochs, transitions=n, minibatches=history,
                    value_scale=p.value_scale)

    def update_episodes(self, episodes, **kwargs):
        c = self.config
        return self.update(RolloutBatch.from_episodes(episodes, c.gamma, c.gae_lambda), **kwargs)

    def save(self, path, *, metadata=None, noise=None):
        """Save arrays + JSON in one NPZ. Loading never imports Torch or pickle."""
        p = self.policy
        payload = dict(format="numpy-feedforward-ppo-v1", policy=p.spec,
                       config=asdict(self.config), optimizer_steps=self.optimizer.steps,
                       updates=self.updates, rng=self.rng.bit_generator.state,
                       value_scale=p.value_scale, value_sample_count=p.value_sample_count,
                       value_mean_square=p.value_mean_square, metadata=metadata or {})
        arrays = {f"parameter/{k}": v for k, v in p.parameters().items()}
        arrays.update({f"adam_m/{k}": v for k, v in self.optimizer.m.items()})
        arrays.update({f"adam_v/{k}": v for k, v in self.optimizer.v.items()})
        if noise is not None:
            payload["noise"] = dict(hold_steps=noise.hold_steps, rng=noise.rng.bit_generator.state)
            arrays.update(noise=noise.noise, noise_age=noise.age)
        arrays["manifest"] = np.asarray(json.dumps(payload, allow_nan=False))
        path = Path(path)
        temporary = path.with_name(path.name+".tmp")
        with temporary.open("wb") as file:
            np.savez(file, **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            payload = json.loads(str(data["manifest"]))
            if payload["format"] != "numpy-feedforward-ppo-v1":
                raise ValueError("unsupported checkpoint format")
            p = GaussianActorCritic(**payload["policy"])
            trainer = cls(p, PPOConfig(**payload["config"]))
            for prefix, destination in (("parameter", p.parameters()), ("adam_m", trainer.optimizer.m),
                                        ("adam_v", trainer.optimizer.v)):
                for name, value in destination.items():
                    array = _finite(data[f"{prefix}/{name}"], f"{prefix}/{name}")
                    if array.shape != value.shape or array.dtype != value.dtype:
                        raise ValueError(f"checkpoint shape/dtype mismatch: {prefix}/{name}")
                    value[...] = array
            p.value_scale = float(payload["value_scale"])
            p.value_sample_count = int(payload["value_sample_count"])
            p.value_mean_square = float(payload["value_mean_square"])
            if not np.isfinite([p.value_scale, p.value_mean_square]).all() or p.value_scale < 1 or (
                    p.value_mean_square < 0 or p.value_sample_count < 0):
                raise ValueError("invalid checkpoint value normalization state")
            trainer.optimizer.steps, trainer.updates = int(payload["optimizer_steps"]), int(payload["updates"])
            trainer.rng.bit_generator.state = payload["rng"]
            noise = None
            if "noise" in payload:
                values, age = data["noise"], data["noise_age"]
                noise = HeldGaussianNoise(*values.shape, hold_steps=payload["noise"]["hold_steps"])
                if age.shape != noise.age.shape or not np.isfinite(values).all() or (age < 0).any():
                    raise ValueError("invalid checkpoint exploration state")
                noise.noise[...] = values
                noise.age[...] = age
                noise.rng.bit_generator.state = payload["noise"]["rng"]
        return trainer, payload["metadata"], noise

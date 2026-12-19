"""NumPy backend for the existing PPO implementations, without recipe changes.

The three batch conventions below reproduce ContinuousPPO, FeedforwardPPO and
SB3 RolloutBuffer. A reproduction can supply the original minibatch permutations
to isolate backend arithmetic from random-number generator differences.
"""
from dataclasses import dataclass
import math

import numpy as np

from .core import Adam, GaussianActorCritic


@dataclass
class NativeBatch:
    observations: np.ndarray
    actions: np.ndarray
    old_log_probs: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    mask: np.ndarray
    critic_observations: np.ndarray | None = None


def continuous_batch(episodes, gamma, lam, normalization, full_batch):
    from .core import gae
    shape = (len(episodes), max(len(e['rewards']) for e in episodes))
    obs = np.zeros((*shape, len(episodes[0]['observations'][0])), dtype=np.float32)
    actions = np.zeros((*shape, len(episodes[0]['actions'][0])), dtype=np.float32)
    logp = np.zeros(shape, dtype=np.float32)
    adv = np.zeros(shape, dtype=np.float64); returns = np.zeros(shape, dtype=np.float64)
    mask = np.zeros(shape, dtype=np.float32)
    for i, ep in enumerate(episodes):
        n = len(ep['rewards'])
        a, r = gae(ep['rewards'], ep['values'], ep['dones'], gamma, lam, ep.get('bootstrap_value', 0.))
        obs[i,:n], actions[i,:n], logp[i,:n] = ep['observations'], ep['actions'], ep['log_prob']
        adv[i,:n], returns[i,:n], mask[i,:n] = a, r, 1.
    valid = mask.astype(bool); values = adv[valid]
    if normalization == 'standard':
        adv[valid] = (values-values.mean())/(values.std()+1e-8)
    elif normalization == 'rms':
        adv[valid] = values/(np.sqrt(np.mean(values*values))+1e-8)
    if full_batch:
        return NativeBatch(obs.reshape(-1, obs.shape[-1]), actions.reshape(-1, actions.shape[-1]),
                           logp.ravel(), adv.astype(np.float32).ravel(), returns.ravel(), mask.ravel())
    return NativeBatch(obs[valid], actions[valid], logp[valid], adv[valid].astype(np.float32),
                       returns[valid], mask[valid])


def device_batch(episodes, gamma, lam):
    advantages, targets = [], []
    for ep in episodes:
        carry = 0.; following = ep.get('bootstrap_value', 0.)
        out = np.zeros(len(ep['rewards']), dtype=np.float32)
        for i in reversed(range(len(out))):
            delta = ep['rewards'][i]+gamma*following*(not ep['dones'][i])-ep['values'][i]
            carry = delta+gamma*lam*(not ep['dones'][i])*carry
            out[i] = carry; following = ep['values'][i]
        advantages.append(out)
        targets.append(out+np.asarray(ep['values'], dtype=np.float32))
    adv = np.concatenate(advantages)
    adv = (adv-adv.mean())/(adv.std(ddof=0)+np.float32(1e-8)) if len(adv)>1 else adv*0
    obs = np.concatenate([e['observations'] for e in episodes]).astype(np.float32)
    actions = np.concatenate([e['latents'] for e in episodes]).astype(np.float32)[:,None]
    logp = np.concatenate([e['log_probs'] for e in episodes]).astype(np.float32)
    return NativeBatch(obs, actions, logp, adv, np.concatenate(targets), np.ones(len(obs), dtype=np.float32))


def motor_batch(arrays, gamma, lam):
    """The original SB3 buffer has one environment and flattened whole episodes."""
    rewards, values, starts = (arrays[k].reshape(-1).astype(np.float32) for k in ('rewards','values','episode_starts'))
    adv = np.zeros_like(values); carry = np.zeros(1, dtype=np.float32)
    for i in reversed(range(len(rewards))):
        next_nonterminal = np.float32(0.) if i == len(rewards)-1 else 1.-starts[i+1]
        next_value = np.float32(0.) if i == len(rewards)-1 else values[i+1]
        delta = rewards[i]+gamma*next_value*next_nonterminal-values[i]
        carry = delta+gamma*lam*next_nonterminal*carry
        adv[i] = carry[0]
    observations = arrays['observations'].reshape(-1, 8).astype(np.float32)
    return NativeBatch(observations[:,:6], arrays['actions'].reshape(-1,1).astype(np.float32),
                       arrays['log_probs'].reshape(-1).astype(np.float32), adv, adv+values,
                       np.ones(len(adv), dtype=np.float32), observations)


class NativeAdam(Adam):
    """CPU Adam equations and operation order used by the original Torch trainers."""
    def step(self, parameters, gradients, rates):
        self.steps += 1
        correction1 = 1-self.beta1**self.steps
        correction2_sqrt = math.sqrt(1-self.beta2**self.steps)
        for key, parameter in parameters.items():
            g = np.asarray(gradients[key], dtype=parameter.dtype)
            # Torch's CPU lerp_ and addcmul_ use these operation groupings.
            self.m[key] += (g-self.m[key])*(1-self.beta1)
            self.v[key] *= self.beta2
            self.v[key] += (1-self.beta2)*g*g
            denominator = np.sqrt(self.v[key])/correction2_sqrt+self.epsilon
            parameter -= (rates[key]/correction1)*self.m[key]/denominator
            if not np.isfinite(parameter).all():
                raise FloatingPointError('nonfinite Adam parameter: '+key)


class FaithfulPPO:
    def __init__(self, policy, *, family, gamma, lam, epochs, minibatch_size, clip,
                 entropy, value_weight, max_grad_norm, adam_epsilon, target_kl=None):
        self.policy, self.family = policy, family
        if family == 'motor':
            policy.spec['log_std_bounds']=None  # Original SB3 gSDE has no log-std clamp.
        self.gamma, self.lam, self.epochs = gamma, lam, epochs
        self.minibatch_size, self.clip = minibatch_size, clip
        self.entropy, self.value_weight, self.max_grad_norm = entropy, value_weight, max_grad_norm
        self.target_kl = target_kl
        self.settings = dict(family=family, gamma=gamma, lam=lam, epochs=epochs,
                             minibatch_size=minibatch_size, clip=clip, entropy=entropy,
                             value_weight=value_weight, max_grad_norm=max_grad_norm,
                             adam_epsilon=adam_epsilon, target_kl=target_kl)
        self.optimizer = NativeAdam(policy.parameters(), epsilon=adam_epsilon)
        self.updates = 0

    def distribution(self, observations, critic_observations=None):
        mean, logstd, values = self.policy.forward(observations, critic_observations)
        # Motor uses constant-basis SB3 gSDE: marginal variance = std^2+1e-6.
        scale = np.exp(logstd)
        if self.family == 'motor':
            scale = np.sqrt(scale*scale+np.float32(1e-6))
        return mean, scale, values

    def forward(self, observations, critic_observations=None):
        mean, scale, values = self.distribution(observations, critic_observations)
        return mean, np.log(scale), values

    def act(self, observations, rng, critic_observations=None, *, noise=None):
        mean, scale, values = self.distribution(observations, critic_observations)
        z = rng.normal(size=mean.shape).astype(np.float32) if noise is None else np.asarray(noise,dtype=np.float32)
        # gSDE samples its weights without the marginal density's epsilon term.
        sample_scale = np.exp(self.policy.log_std) if self.family == 'motor' else scale
        actions = mean+sample_scale*z
        return actions,self.log_prob(actions,mean,scale),values

    def prepare_episodes(self, episodes):
        if self.family == 'motor':
            observations=np.concatenate([e.critic_observations for e in episodes])
            arrays=dict(observations=observations,actions=np.concatenate([e.actions for e in episodes]),
                        rewards=np.concatenate([e.rewards for e in episodes]).astype(np.float32),
                        values=np.concatenate([e.values for e in episodes]).astype(np.float32),
                        log_probs=np.concatenate([e.log_probs for e in episodes]).astype(np.float32),
                        episode_starts=np.concatenate([np.r_[True,np.zeros(len(e.actions)-1,dtype=bool)] for e in episodes]))
            return motor_batch(arrays,self.gamma,self.lam)
        rows=[]
        for ep in episodes:
            row=dict(observations=ep.observations.tolist(),actions=ep.actions.tolist(),
                     rewards=ep.rewards.tolist(),values=ep.values.tolist(),
                     log_prob=ep.log_probs.tolist(),dones=ep.terminals.tolist())
            if self.family=='device':
                row.update(latents=ep.actions[:,0].tolist(),log_probs=ep.log_probs.tolist())
            rows.append(row)
        if self.family=='device':return device_batch(rows,self.gamma,self.lam)
        normalization='rms' if self.policy.spec['mean_transform']=='anchored' else 'standard'
        return continuous_batch(rows,self.gamma,self.lam,normalization,self.minibatch_size is None)

    def log_prob(self, actions, mean, scale):
        return (-((actions-mean)**2)/(2*(scale**2))-np.log(scale)-math.log(math.sqrt(2*math.pi))).sum(axis=-1)

    def loss_and_gradients(self, batch, indices):
        p = self.policy; ix = np.asarray(indices); mask = batch.mask[ix]
        denominator = max(np.float32(1.), mask.sum(dtype=np.float32))
        critic_obs = None if batch.critic_observations is None else batch.critic_observations[ix]
        mean, raw_logstd, values, cache = p.forward(batch.observations[ix], critic_obs, cache=True)
        raw_scale = np.exp(raw_logstd)
        variance = raw_scale*raw_scale
        if self.family == 'motor': variance = variance+np.float32(1e-6)
        scale = np.sqrt(variance) if self.family == 'motor' else raw_scale
        logstd = np.log(scale)
        actions = batch.actions[ix]
        logp = self.log_prob(actions, mean, scale)
        logratio = logp-batch.old_log_probs[ix]
        ratio = np.exp(logratio)
        advantages = batch.advantages[ix].copy()
        if self.family == 'motor' and len(ix)>1:
            advantages = (advantages-advantages.mean())/(advantages.std(ddof=1)+np.float32(1e-8))
        policy_loss = -(np.minimum(ratio*advantages, np.clip(ratio,1-self.clip,1+self.clip)*advantages)*mask).sum()/denominator
        live = ((advantages >= 0) & (ratio <= 1+self.clip)) | ((advantages < 0) & (ratio >= 1-self.clip))
        dlogp = -advantages*ratio*live*mask/denominator
        residual = actions-mean
        dmean = dlogp[:,None]*residual/variance
        entropy = np.float32((logstd+.5*math.log(2*math.pi*math.e)).sum())
        dstd = (dlogp[:,None]*(residual*residual/variance-1)).sum(axis=0)-self.entropy
        if self.family == 'motor': dstd *= (raw_scale*raw_scale)/variance
        value_scale = np.float32(p.value_scale)
        if self.family == 'continuous':
            # ContinuousPPO normalizes float64 targets before narrowing to float32.
            normalized_targets = (batch.returns[ix]/p.value_scale).astype(np.float32)
            difference = values/value_scale-normalized_targets
        else:
            difference = (values-batch.returns[ix].astype(np.float32))/value_scale
        value_loss = (difference*difference*mask).sum()/denominator
        dvalues = 2*self.value_weight*difference*mask/(denominator*value_scale)
        gradients = p.backward(dmean, dstd, dvalues, cache)
        loss = policy_loss+self.value_weight*value_loss-self.entropy*entropy
        kl = np.mean((np.exp(logratio)-1)-logratio)
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients.values()):
            raise FloatingPointError('nonfinite PPO loss/gradient')
        return float(loss), gradients, float(kl)

    def update(self, batch, *, permutations, rates, value_normalization=False):
        p = self.policy
        if value_normalization:
            valid = batch.returns[batch.mask.astype(bool)].astype(np.float64)
            count, size = p.value_sample_count, len(valid)
            square = p.value_mean_square*(count/(count+size))+np.mean(valid*valid)*(size/(count+size))
            scale = max(1., float(np.sqrt(square)))
            factor = p.value_scale/scale
            last = len(p.critic.sizes)-2
            for suffix in ('weight','bias'):
                name = f'critic.{last}.{suffix}'
                p.parameters()[name] *= factor
                self.optimizer.m[name] *= factor
                self.optimizer.v[name] *= factor*factor
            p.value_scale, p.value_mean_square, p.value_sample_count = scale, square, count+size
        history = []; stopped = False
        for epoch in range(self.epochs):
            if self.minibatch_size is None:
                order = np.arange(len(batch.actions)); size = len(order)
            else:
                order = permutations[epoch]; size = self.minibatch_size
                if len(order) != len(batch.actions):
                    raise ValueError('reproduction permutation length mismatch')
            for start in range(0,len(order),size):
                loss, gradients, kl = self.loss_and_gradients(batch, order[start:start+size])
                if self.target_kl is not None and kl>1.5*self.target_kl:
                    stopped = True; break
                norms = np.asarray([np.linalg.norm(g.ravel()) for g in gradients.values()],dtype=np.float32)
                norm = np.linalg.norm(norms)
                factor = np.clip(np.float32(self.max_grad_norm)/(norm+np.float32(1e-6)),None,1.)
                self.optimizer.step(p.parameters(), {k:g*factor for k,g in gradients.items()}, rates)
                history.append(dict(loss=loss, gradient_norm=float(norm), kl=kl))
            if stopped: break
        self.updates += 1
        return dict(updates=self.updates, optimizer_steps=len(history), early_stop=stopped, minibatches=history)

    def save(self, path, metadata=None):
        from .core import PPO
        storage = PPO(self.policy)
        storage.optimizer, storage.updates = self.optimizer, self.updates
        storage.save(path, metadata=dict(metadata or {}, faithful_settings=self.settings))

    @classmethod
    def load(cls, path):
        from .core import PPO
        storage, metadata, _ = PPO.load(path)
        backend = cls(storage.policy, **metadata['faithful_settings'])
        backend.optimizer.m = storage.optimizer.m
        backend.optimizer.v = storage.optimizer.v
        backend.optimizer.steps = storage.optimizer.steps
        backend.updates = storage.updates
        return backend, metadata

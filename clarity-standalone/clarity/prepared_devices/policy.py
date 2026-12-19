"""Pure policy coordinate helpers; training uses clarity.numpy_backend."""

import math

import numpy as np

_NODES,_WEIGHTS=np.polynomial.hermite.hermgauss(32)

def observation(env):
    m=env.model;a,b,c,d=m.bounds
    return np.asarray([(env.state[0]-(a+b)/2)/((b-a)/2),
        (env.state[m.tracked]-m.target)/(d-c),min(1.,env.held*m.dt/m.hold),
        min(1.,env.steps*m.dt/m.horizon)],dtype=np.float32)

def command(latent, model):
    a,b=model.action_bounds
    return (a+b)/2+(b-a)/2*math.tanh(float(latent))

def advantages(trajectory,gamma=.9995,lam=.95):
    rewards,values,dones=trajectory["rewards"],trajectory["values"],trajectory["dones"]
    carry=0.;out=np.zeros(len(rewards),dtype=np.float32)
    following=trajectory.get("bootstrap_value",0.)
    for i in reversed(range(len(rewards))):
        delta=rewards[i]+gamma*following*(not dones[i])-values[i]
        carry=delta+gamma*lam*(not dones[i])*carry
        out[i]=carry;following=values[i]
    return out,out+np.asarray(values,dtype=np.float32)

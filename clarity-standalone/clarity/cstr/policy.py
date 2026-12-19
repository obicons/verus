"""Pure policy coordinate helpers; training uses clarity.numpy_backend."""


import numpy as np

def normalize_observation(observation,model):
    c,t,u,target=map(float,observation)
    l=model.limits
    return np.asarray([(c-target)/model.task.concentrationScale,
        (t-(l.state[1][0]+l.state[1][1])/2)/
            ((l.state[1][1]-l.state[1][0])/2),
        (u-(l.input[0]+l.input[1])/2)/
            ((l.input[1]-l.input[0])/2),
        (target-(model.target_range[0]+model.target_range[1])/2)/((model.target_range[1]-model.target_range[0])/2)],dtype=np.float32)


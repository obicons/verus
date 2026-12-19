"""Neural-controller observation scales, from the pendulum's design file
(sysml-models/uniform/pendulum/design.json, training.observation_scales)."""


from clarity.methods import only as _only
_MODEL = _only('free-coordinate')   # the model whose SysML properties choose this method (clarity.methods)

def observation_scales():
    """Controller input name -> divisor, in declaration order."""
    from clarity.design import training
    return {k: float(v) for k, v in training(_MODEL)['observation_scales'].items()}

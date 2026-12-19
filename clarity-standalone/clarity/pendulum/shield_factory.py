"""The pendulum shield shared by training and evaluation: the Taylor table."""
def make_pendulum_shield(model_path,*,backend='taylor-lookup'):
    if backend!='taylor-lookup':raise ValueError('the pendulum shield is the Taylor table (taylor-lookup)')
    from clarity.taylor_lookup.adapters import FirstOrderPendulum
    return FirstOrderPendulum(model_path)

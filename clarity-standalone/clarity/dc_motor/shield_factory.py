"""The motor shield shared by preparation and rollouts: the Taylor table."""
def make_motor_shield(model, *, backend='taylor-lookup'):
    if backend!='taylor-lookup':raise ValueError('the motor shield is the Taylor table (taylor-lookup)')
    from clarity.taylor_lookup.adapters import FirstOrderMotor
    return FirstOrderMotor(model)

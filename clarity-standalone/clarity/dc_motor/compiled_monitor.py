"""Specialize the motor's bridge and endpoint gate into straight-line code.

The bridge voltage is the uniform SysML bridge's transition (its guards and
assignments, in their binary64 evaluation order). The endpoint is
MotorModel.held_step, the exact held-input solution, in its evaluation order.
The acceptance gate is the shield's (dc_motor.shield.endpoint_accepted), with
the model's values written as binary64 literals.
"""


def specialize(model):
    from clarity.dc_motor.shield import recovery_bounds
    p, supply = model.parameters, model.supply
    r = lambda x: repr(float(x))
    voltage = model.bridge_source
    def held(row):
        M,G=model.M,model.G
        return f'((({float(M[row,0])!r})*w+({float(M[row,1])!r})*i)+({float(G[row])!r})*v)'
    c, z = (r(v) for v in recovery_bounds(model))   # the shield's region, from the SysML rates
    momentum = f'(w+({c}*i))'
    V, I = r(supply.voltage), r(p.limit)
    accepted = (f'((((((v>=(-{V}))&(v<={V}))&(i>=(-{I})))&(i<={I}))&'
                f'({momentum}>=(-{z})))&({momentum}<={z}))')
    source=('def transition(w,i,action):\n    v='+voltage+'\n    return '+
            held(0)+','+held(1)+',v\n'+
            'def accepts(w,i,v):\n    return '+accepted+'\n')
    namespace={'__builtins__':{}}
    exec(compile(source,'<source-bound motor preflight>','exec'),namespace)
    return namespace['transition'],namespace['accepts'],source


def native_source(model):
    """Translate the same specialized source trees to strict binary64 C++."""
    import ast
    source=specialize(model)[2]
    def emit(node):
        if isinstance(node,ast.Constant):return float(node.value).hex()
        if isinstance(node,ast.Name):return node.id
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
            return '('+('-' if isinstance(node.op,ast.USub) else '+')+emit(node.operand)+')'
        if isinstance(node,ast.BinOp):
            op={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/',ast.BitAnd:'&',ast.BitOr:'|'}[type(node.op)]
            return '('+emit(node.left)+op+emit(node.right)+')'
        if isinstance(node,ast.Compare) and len(node.ops)==1:
            op={ast.Lt:'<',ast.Gt:'>',ast.LtE:'<=',ast.GtE:'>=',ast.Eq:'==',ast.NotEq:'!='}[type(node.ops[0])]
            return '('+emit(node.left)+op+emit(node.comparators[0])+')'
        if isinstance(node,ast.IfExp):return '('+emit(node.test)+'?'+emit(node.body)+':'+emit(node.orelse)+')'
        raise ValueError('unsupported native source expression: '+ast.dump(node))
    transition,accepts=ast.parse(source).body
    assignment,returned=transition.body
    values=returned.value.elts
    return ('inline void source_transition(double w,double i,double action,double*out){\n'
            ' const double v='+emit(assignment.value)+';\n'+
            ''.join(' out['+str(k)+']='+emit(value)+';\n' for k,value in enumerate(values))+'}\n'
            'inline bool source_accepts(double w,double i,double v){return '+emit(accepts.body[0].value)+';}\n')

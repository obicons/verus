"""Per-model design files (sysml-models/uniform/<model>/design.json): the design
choices that are not model facts (estimator design, CUSUM settings, training
rewards). Expressions are evaluated in exact rationals over the model's own
SysML values (sensor.<attribute>, plant.<attribute>), the hold period h, named
values of the same section, and root12 = sqrt(1/12) in binary64."""
import ast, json, math
from functools import lru_cache
from fastq import Q
from clarity.uniform_model import model_path

SCHEMA = 'clarity.model-design.v1'
ROOT12 = Q(math.sqrt(1/12))


def pipeline_name(model):
    """The model's name on the command line and in run folders (design.json 'pipeline_name'; by
    default its folder name in sysml-models/uniform)."""
    return load(model).get('pipeline_name', model)


def display_name(model):
    """The model's name in the results documents, from its SysML: the system part's definition name
    without its 'System' suffix, its words split at capitals (RotaryInvertedPendulumSystem: "Rotary
    inverted pendulum"); an acronym stays whole."""
    import re
    from clarity.uniform_model import load as source
    u = source(model_path(model))
    name = u.parser.system_type.removesuffix('System')
    words = re.findall(r'[A-Z]+(?=[A-Z][a-z]|$)|[A-Z][a-z]*|[a-z]+|[0-9]+', name)
    words = [w if (w.isupper() and len(w) > 1) else w.lower() for w in words]
    return ' '.join(words)[:1].upper()+' '.join(words)[1:]


@lru_cache(None)
def _margins():
    from clarity.uniform_model import UNIFORM
    return json.loads((UNIFORM/'Rounding-margins.json').read_text())


def margins(model):
    """The model's margins, tolerances and roundings (sysml-models/uniform/Rounding-margins.json)."""
    return _margins()[folder(model)]


def folder(name):
    """The model folder of a pipeline name or a folder name."""
    from clarity.verification.uniform import MODELS
    found = [m for m in MODELS if name in (m, pipeline_name(m))]
    if len(found) != 1:
        raise ValueError(f'unknown model {name!r} (known: {sorted(MODELS)})')
    return found[0]


def training(model):
    """The model's training settings (design.json, section 'training')."""
    return load(folder(model))['training']


@lru_cache(None)
def load(model):
    path = model_path(model).with_name('design.json')
    d = json.loads(path.read_text())
    if d.get('schema') != SCHEMA or d.get('model') != model:
        raise ValueError('not the design file of '+model+': '+str(path))
    return d


def evaluate(text, names, part):
    """Exact value of a design expression. part(role, attribute) reads a SysML value."""
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return Q(str(n.value)) if isinstance(n.value, float) else Q(n.value)
        if isinstance(n, ast.Name):
            if n.id == 'root12': return ROOT12
            if n.id in names: return names[n.id]
            raise ValueError('unknown design name: '+n.id)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ('sensor', 'plant'):
            return part(n.value.id, n.attr)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a+b
            if isinstance(n.op, ast.Sub): return a-b
            if isinstance(n.op, ast.Mult): return a*b
            if isinstance(n.op, ast.Div): return a/b
        raise ValueError('unsupported design expression: '+text)
    return ev(ast.parse(str(text), mode='eval'))

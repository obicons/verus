import Monitor.Config.Yaml
import Monitor.STL

/-!
# Monitor configuration

The configuration file is YAML: a list of formulas with weights.

```yaml
- formula: brake > 0.5 -> once[0, 2] speed < 5
  weight: 3
- formula: historically[0, 10] speed >= 0
  weight: 4
```

Formulas use the syntax of `Monitor.STL.Parse`. A formula that YAML would not
read as a plain string (e.g. one starting with `|`, or containing `: ` or
` #`) must be quoted. Weights are non-negative numbers, and at least one must
be positive. Every period the monitor picks formula `i` with probability
`weight i / Σ weights`.
-/

namespace Monitor.Config

open Monitor.STL

/-- A validated entry. -/
structure Entry where
  text    : String
  formula : Formula
  weight  : Float
  deriving Inhabited

/-- Parse and validate configuration text. -/
def parse (yaml : String) : Except String (Array Entry) := do
  let raw ← decodeYaml yaml
  if raw.isEmpty then throw "configuration lists no formulas"
  let mut entries := #[]
  for h : i in [0:raw.size] do
    let r := raw[i]
    let φ ← match Parse.formula? r.formula with
      | .ok φ => pure φ
      | .error e => throw s!"entry {i}: formula: {e}"
    if let .error e := Monitor.create φ then throw s!"entry {i}: formula: {e}"
    unless r.weight ≥ 0 && !r.weight.isInf do
      throw s!"entry {i}: weight must be a finite, non-negative number"
    entries := entries.push { text := r.formula, formula := φ, weight := r.weight }
  unless entries.foldl (· + ·.weight) 0 > 0 do throw "at least one weight must be positive"
  return entries

/-- Read and validate the configuration file at `path`. -/
def load (path : System.FilePath) : IO (Except String (Array Entry)) := do
  try
    return parse (← IO.FS.readFile path)
  catch e =>
    return .error s!"cannot read {path}: {e}"

/-- Pick an index with probability proportional to its weight. Entries with
weight `0` are never picked. Requires a positive total weight. -/
def pickWeighted (weights : Array Float) (g : StdGen) : Nat × StdGen :=
  let total := weights.foldl (· + ·) 0
  -- A uniform draw in [0, total) with 53 bits of precision.
  let (r, g) := randNat g 0 (2 ^ 53 - 1)
  let u := r.toFloat / 9007199254740992.0 * total
  let rec go (i : Nat) (acc : Float) (lastPositive : Nat) : Nat :=
    if h : i < weights.size then
      let w := weights[i]
      if w > 0 && u < acc + w then i
      else go (i + 1) (acc + w) (if w > 0 then i else lastPositive)
    else lastPositive  -- only reachable through rounding at the top end
  termination_by weights.size - i
  (go 0 0 0, g)

end Monitor.Config

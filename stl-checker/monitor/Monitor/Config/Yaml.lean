module

public import L4YAML.Schema.Api
public import L4YAML.Schema.Deriving

/-!
YAML decoding of the configuration file (see `Monitor.Config`). Kept in its
own module-system file because L4YAML is built for the module system.
-/

@[expose] public section

namespace Monitor.Config

/-- One entry of the configuration file, as written. -/
structure RawEntry where
  formula : String
  weight  : Float
  deriving Repr, L4YAML.Schema.FromYaml

/-- Decode a YAML list of `{formula, weight}` mappings. -/
def decodeYaml (yaml : String) : Except String (Array RawEntry) :=
  match L4YAML.parseAs (Array RawEntry) yaml with
  | .ok r => .ok r
  | .error e => .error s!"invalid configuration: {e.toString}"

end Monitor.Config

end

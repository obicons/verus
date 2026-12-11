/-!
# STL formulas

Syntax of the Signal Temporal Logic fragment supported by the online monitor.

Signals are referred to by name. Atomic predicates compare two real-valued
expressions over signals; their quantitative (robustness) semantics is the
signed distance `rhs - lhs` (for `lhs ≤ rhs`) and so on.

Past-time operators make a verdict decidable the moment a sample arrives:

* `once I φ`          — φ held at some point whose age lies in `I`
                         (past-time "eventually", `◇⁻_I φ`).
* `historically I φ`  — φ held at every point whose age lies in `I`
                         (past-time "always", `□⁻_I φ`).
* `since I φ ψ`       — ψ held at some point whose age lies in `I`, and φ has
                         held at every point after it (`φ S_I ψ`).
* `prev φ`            — φ held at the previous point (`⊖ φ`).

Future-time operators delay the verdict until their (bounded) window has
passed:

* `eventually I φ`    — φ holds at some point whose distance lies in `I`
                         (`◇_I φ`, `F_I φ`).
* `always I φ`        — φ holds at every point whose distance lies in `I`
                         (`□_I φ`, `G_I φ`).
* `until I φ ψ`       — ψ holds at some point whose distance lies in `I`, and φ
                         holds at every point before it, from the current one
                         on (`φ U_I ψ`).

The age of a past point `i` evaluated at the current point `j` is
`t_j - t_i`; the distance of a future point `i` is `t_i - t_j`.
-/

namespace Monitor.STL

/-- A closed time interval `[lo, hi]`, with `hi` possibly `∞`. -/
structure Interval where
  lo : Float := 0
  hi : Float := Float.inf
  deriving Repr, Inhabited

namespace Interval

/-- `[0, ∞)`. -/
def unbounded : Interval := {}

/-- `[lo, hi]`. -/
def mk' (lo hi : Float) : Interval := ⟨lo, hi⟩

/-- `[0, hi]`. -/
def upTo (hi : Float) : Interval := ⟨0, hi⟩

def isValid (I : Interval) : Bool := 0 ≤ I.lo && I.lo ≤ I.hi

instance : ToString Interval where
  toString I := s!"[{I.lo}, {if I.hi == Float.inf then "∞" else toString I.hi}]"

end Interval

/-- Real-valued expressions over signals. -/
inductive Expr where
  | sig   (name : String)
  | const (c : Float)
  | add   (a b : Expr)
  | sub   (a b : Expr)
  | mul   (a b : Expr)
  | neg   (a : Expr)
  | abs   (a : Expr)
  deriving Repr, Inhabited

namespace Expr

instance : Coe String Expr := ⟨sig⟩
instance : OfScientific Expr := ⟨fun m s e => const (OfScientific.ofScientific m s e)⟩
instance (n : Nat) : OfNat Expr n := ⟨const n.toFloat⟩
instance : Add Expr := ⟨add⟩
instance : Sub Expr := ⟨sub⟩
instance : Mul Expr := ⟨mul⟩
instance : Neg Expr := ⟨neg⟩

/-- Names of all signals mentioned in the expression (with repetitions). -/
def signals : Expr → Array String → Array String
  | sig n,   acc => acc.push n
  | const _, acc => acc
  | add a b, acc | sub a b, acc | mul a b, acc => b.signals (a.signals acc)
  | neg a,   acc | abs a,   acc => a.signals acc

protected def toString : Expr → String
  | sig n   => n
  | const c => toString c
  | add a b => s!"({a.toString} + {b.toString})"
  | sub a b => s!"({a.toString} - {b.toString})"
  | mul a b => s!"({a.toString} * {b.toString})"
  | neg a   => s!"-{a.toString}"
  | abs a   => s!"|{a.toString}|"

instance : ToString Expr := ⟨Expr.toString⟩

end Expr

/-- Comparison operators for atomic predicates. -/
inductive Cmp where
  | lt | le | gt | ge
  deriving Repr, Inhabited, BEq

instance : ToString Cmp where
  toString | .lt => "<" | .le => "≤" | .gt => ">" | .ge => "≥"

/-- Past-time STL formulas. -/
inductive Formula where
  | tt
  | ff
  /-- Atomic predicate `lhs op rhs`. -/
  | pred         (lhs : Expr) (op : Cmp) (rhs : Expr)
  | not          (φ : Formula)
  | and          (φ ψ : Formula)
  | or           (φ ψ : Formula)
  | implies      (φ ψ : Formula)
  | prev         (φ : Formula)
  | once         (I : Interval) (φ : Formula)
  | historically (I : Interval) (φ : Formula)
  | since        (I : Interval) (φ ψ : Formula)
  | eventually   (I : Interval) (φ : Formula)
  | always       (I : Interval) (φ : Formula)
  | «until»      (I : Interval) (φ ψ : Formula)
  deriving Repr, Inhabited

namespace Formula

def lt (a b : Expr) : Formula := pred a .lt b
def le (a b : Expr) : Formula := pred a .le b
def gt (a b : Expr) : Formula := pred a .gt b
def ge (a b : Expr) : Formula := pred a .ge b

/-- Conjunction of a list of formulas (`tt` if empty). -/
def all : List Formula → Formula
  | []      => tt
  | [φ]     => φ
  | φ :: φs => and φ (all φs)

/-- Disjunction of a list of formulas (`ff` if empty). -/
def any : List Formula → Formula
  | []      => ff
  | [φ]     => φ
  | φ :: φs => or φ (any φs)

/-- Names of all signals mentioned in the formula (with repetitions). -/
def signals : Formula → Array String → Array String
  | tt, acc | ff, acc => acc
  | pred l _ r, acc => r.signals (l.signals acc)
  | not φ, acc | prev φ, acc | once _ φ, acc | historically _ φ, acc
  | eventually _ φ, acc | always _ φ, acc => φ.signals acc
  | and φ ψ, acc | or φ ψ, acc | implies φ ψ, acc | since _ φ ψ, acc | «until» _ φ ψ, acc =>
      ψ.signals (φ.signals acc)

/-- All intervals in the formula are well formed (`0 ≤ lo ≤ hi`). -/
def wellFormed : Formula → Bool
  | tt | ff | pred .. => true
  | not φ | prev φ => φ.wellFormed
  | and φ ψ | or φ ψ | implies φ ψ => φ.wellFormed && ψ.wellFormed
  | once I φ | historically I φ | eventually I φ | always I φ => I.isValid && φ.wellFormed
  | since I φ ψ | «until» I φ ψ => I.isValid && φ.wellFormed && ψ.wellFormed

/-- Whether the formula uses a future-time operator (its verdicts may then be
delayed). -/
def hasFuture : Formula → Bool
  | tt | ff | pred .. => false
  | not φ | prev φ | once _ φ | historically _ φ => φ.hasFuture
  | and φ ψ | or φ ψ | implies φ ψ | since _ φ ψ => φ.hasFuture || ψ.hasFuture
  | eventually .. | always .. | «until» .. => true

/-- How far into the future the formula looks: the longest delay, in time
units, between a point and its verdict (`∞` if a future operator is
unbounded, `0` for past-time formulas). -/
def horizon : Formula → Float
  | tt | ff | pred .. => 0
  | not φ | prev φ | once _ φ | historically _ φ => φ.horizon
  | and φ ψ | or φ ψ | implies φ ψ | since _ φ ψ => max φ.horizon ψ.horizon
  | eventually I φ | always I φ => I.hi + φ.horizon
  | «until» I φ ψ => I.hi + max φ.horizon ψ.horizon

protected def toString : Formula → String
  | tt => "⊤"
  | ff => "⊥"
  | pred l op r => s!"{l} {op} {r}"
  | not φ => s!"¬{φ.toString}"
  | and φ ψ => s!"({φ.toString} ∧ {ψ.toString})"
  | or φ ψ => s!"({φ.toString} ∨ {ψ.toString})"
  | implies φ ψ => s!"({φ.toString} → {ψ.toString})"
  | prev φ => s!"⊖{φ.toString}"
  | once I φ => s!"◇⁻{I} {φ.toString}"
  | historically I φ => s!"□⁻{I} {φ.toString}"
  | since I φ ψ => s!"({φ.toString} S{I} {ψ.toString})"
  | eventually I φ => s!"◇{I} {φ.toString}"
  | always I φ => s!"□{I} {φ.toString}"
  | «until» I φ ψ => s!"({φ.toString} U{I} {ψ.toString})"

instance : ToString Formula := ⟨Formula.toString⟩

end Formula
end Monitor.STL

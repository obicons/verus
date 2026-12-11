import Monitor.STL.Formula

/-!
# Text syntax for STL formulas

Accepts both the output of `Formula.toString` and an ASCII spelling:

| construct              | unicode           | ASCII                          |
|------------------------|-------------------|--------------------------------|
| true / false           | `⊤` `⊥`           | `true` `false`                 |
| negation               | `¬φ`              | `!φ`, `not φ`                  |
| conjunction            | `φ ∧ ψ`           | `φ && ψ`, `φ and ψ`            |
| disjunction            | `φ ∨ ψ`           | `φ \|\| ψ`, `φ or ψ`           |
| implication            | `φ → ψ`           | `φ -> ψ`                       |
| previous point         | `⊖φ`              | `prev φ`                       |
| once in `I`            | `◇⁻I φ`           | `once I φ`                     |
| historically in `I`    | `□⁻I φ`           | `historically I φ`             |
| since in `I`           | `φ S I ψ`         | `φ since I ψ`                  |
| eventually in `I`      | `◇I φ`            | `F I φ`, `eventually I φ`      |
| always in `I`          | `□I φ`            | `G I φ`, `always I φ`          |
| until in `I`           | `φ U I ψ`         | `φ until I ψ`                  |
| comparison             | `e ≤ e`, `e ≥ e`  | `e < e`, `e <= e`, `e > e`, `e >= e` |
| expressions            | `+ - * -e \|e\|`, numbers, signal names |              |

Intervals are written `[lo, hi]` (`hi` may be `∞` or `inf`) and may be
omitted, meaning `[0, ∞]`. Binding strength, loosest first: `→` (right
associative), `∨`, `∧`, `S`/`U` (left associative), then the prefix operators.
`#` starts a comment that runs to the end of the line.

The words `true false not and or prev once historically since eventually
always until` and the letters `S U F G` are reserved and cannot be signal
names.
-/

namespace Monitor.STL.Parse

inductive Tok where
  | num   (f : Float)
  | ident (s : String)
  | sym   (s : String)
  deriving Inhabited, BEq

instance : ToString Tok where
  toString
    | .num f => toString f
    | .ident s => s
    | .sym s => s

private def isIdentStart (c : Char) : Bool := c.isAlpha || c == '_'
private def isIdentChar (c : Char) : Bool := c.isAlphanum || c == '_' || c == '.'

/-- `m × 10^e` as a correctly rounded `Float`. -/
private def sci (m : Nat) (e : Int) : Float :=
  if e ≥ 0 then Float.ofScientific m false e.toNat else Float.ofScientific m true (-e).toNat

private def digits (cs : List Char) : Nat × Nat × List Char :=
  -- (value, number of digits, rest)
  let ds := cs.takeWhile Char.isDigit
  (ds.foldl (fun n c => 10 * n + (c.toNat - '0'.toNat)) 0, ds.length, cs.drop ds.length)

/-- Multi-character symbols, longest first. -/
private def symbols : List String :=
  ["<=", ">=", "&&", "||", "->", "◇⁻", "□⁻",
   "(", ")", "[", "]", ",", "+", "-", "*", "|", "<", ">", "≤", "≥",
   "!", "¬", "∧", "∨", "→", "⊤", "⊥", "⊖", "◇", "□", "∞"]

partial def tokenize (s : String) : Except String (Array Tok) := go s.toList #[]
where
  go : List Char → Array Tok → Except String (Array Tok)
    | [], acc => .ok acc
    | c :: cs, acc =>
      if c.isWhitespace then go cs acc
      else if c == '#' then go (cs.dropWhile (· != '\n')) acc
      else if c.isDigit then
        let (ip, _, rest) := digits (c :: cs)
        let (fp, fd, rest) := match rest with
          | '.' :: r => digits r
          | r => (0, 0, r)
        let (ex, rest) : Int × List Char := match rest with
          | e :: r =>
            if e == 'e' || e == 'E' then
              let (neg, r) := match r with
                | '-' :: r => (true, r)
                | '+' :: r => (false, r)
                | r => (false, r)
              let (v, n, r) := digits r
              if n == 0 then (0, e :: r) else (if neg then -(v : Int) else v, r)
            else (0, rest)
          | [] => (0, [])
        go rest (acc.push (.num (sci (ip * 10 ^ fd + fp) (ex - fd))))
      else if isIdentStart c then
        let w := c :: cs.takeWhile isIdentChar
        let rest := cs.drop (w.length - 1)
        let tok := match String.ofList w with
          | "inf" => .sym "∞"
          | w => .ident w
        go rest (acc.push tok)
      else
        match symbols.find? (fun sym => sym.toList.isPrefixOf (c :: cs)) with
        | some sym => go ((c :: cs).drop sym.length) (acc.push (.sym sym))
        | none => .error s!"unexpected character '{c}'"

/-- Words that cannot be signal names. -/
def reserved : List String :=
  ["true", "false", "not", "and", "or", "prev", "once", "historically", "since",
   "eventually", "always", "until", "S", "U", "F", "G"]

abbrev P := StateT Nat (ReaderT (Array Tok) (Except String))

private def peek : P (Option Tok) := do return (← read)[← get]?

private def advance : P Unit := modify (· + 1)

private def fail {α} (what : String) : P α := do
  match ← peek with
  | some t => throw s!"expected {what}, found '{t}' (token {← get})"
  | none => throw s!"expected {what}, found end of input"

/-- Consume the next token if it is one of `toks`. -/
private def eat (toks : List Tok) : P Bool := do
  match ← peek with
  | some t => if toks.contains t then advance; return true else return false
  | none => return false

private def expect (t : Tok) : P Unit := do
  unless ← eat [t] do fail s!"'{t}'"

private def number : P Float := do
  match ← peek with
  | some (.num f) => advance; return f
  | _ => fail "a number"

private def interval : P Interval := do
  unless ← eat [.sym "["] do return .unbounded
  let lo ← number
  expect (.sym ",")
  let hi ← if ← eat [.sym "∞"] then pure Float.inf else number
  expect (.sym "]")
  return ⟨lo, hi⟩

mutual
  private partial def factor : P Expr := do
    match ← peek with
    | some (.num f) => advance; return .const f
    | some (.ident s) =>
      if reserved.contains s then fail "an expression"
      else advance; return .sig s
    | some (.sym "-") => advance; return .neg (← factor)
    | some (.sym "(") =>
      advance
      let e ← expr
      expect (.sym ")")
      return e
    | some (.sym "|") =>
      advance
      let e ← expr
      expect (.sym "|")
      return .abs e
    | _ => fail "an expression"

  private partial def term : P Expr := do
    let mut e ← factor
    while ← eat [.sym "*"] do e := .mul e (← factor)
    return e

  private partial def expr : P Expr := do
    let mut e ← term
    repeat
      if ← eat [.sym "+"] then e := .add e (← term)
      else if ← eat [.sym "-"] then e := .sub e (← term)
      else break
    return e
end

private def cmp : P Cmp := do
  match ← peek with
  | some (.sym "<") => advance; return .lt
  | some (.sym "<=") | some (.sym "≤") => advance; return .le
  | some (.sym ">") => advance; return .gt
  | some (.sym ">=") | some (.sym "≥") => advance; return .ge
  | _ => fail "a comparison operator"

private def pred : P Formula := do
  let l ← expr
  let op ← cmp
  return .pred l op (← expr)

mutual
  private partial def formula : P Formula := do
    let l ← disj
    if ← eat [.sym "->", .sym "→"] then return .implies l (← formula)
    return l

  private partial def disj : P Formula := do
    let mut l ← conj
    while ← eat [.sym "||", .sym "∨", .ident "or"] do l := .or l (← conj)
    return l

  private partial def conj : P Formula := do
    let mut l ← sinceF
    while ← eat [.sym "&&", .sym "∧", .ident "and"] do l := .and l (← sinceF)
    return l

  private partial def sinceF : P Formula := do
    let mut l ← unary
    repeat
      if ← eat [.ident "S", .ident "since"] then
        let I ← interval
        l := .since I l (← unary)
      else if ← eat [.ident "U", .ident "until"] then
        let I ← interval
        l := .until I l (← unary)
      else break
    return l

  private partial def unary : P Formula := do
    if ← eat [.sym "!", .sym "¬", .ident "not"] then return .not (← unary)
    if ← eat [.sym "⊖", .ident "prev"] then return .prev (← unary)
    if ← eat [.sym "◇⁻", .ident "once"] then
      let I ← interval
      return .once I (← unary)
    if ← eat [.sym "□⁻", .ident "historically"] then
      let I ← interval
      return .historically I (← unary)
    if ← eat [.sym "◇", .ident "F", .ident "eventually"] then
      let I ← interval
      return .eventually I (← unary)
    if ← eat [.sym "□", .ident "G", .ident "always"] then
      let I ← interval
      return .always I (← unary)
    atom

  private partial def atom : P Formula := do
    if ← eat [.sym "⊤", .ident "true"] then return .tt
    if ← eat [.sym "⊥", .ident "false"] then return .ff
    if (← peek) == some (.sym "(") then
      -- Either a parenthesized formula or a predicate starting with a
      -- parenthesized expression: try the former, then backtrack.
      -- (`StateT`'s `try` restores the position on failure.)
      try
        advance
        let f ← formula
        expect (.sym ")")
        return f
      catch _ => pred
    else pred
end

/-- Parse an STL formula. -/
def formula? (s : String) : Except String Formula := do
  let toks ← tokenize s
  let (f, pos) ← (formula.run 0).run toks
  if pos < toks.size then
    throw s!"unexpected '{toks[pos]!}' after end of formula (token {pos})"
  return f

end Monitor.STL.Parse

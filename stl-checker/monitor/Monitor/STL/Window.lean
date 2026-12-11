import Monitor.STL.Deque

/-!
# Incremental state of the temporal operators

* `SinceState`: `φ S_[a,b] ψ` (and through it `once` / `historically`). A
  verdict per point, immediately.
* `UntilState`: `φ U_[a,b] ψ` (and through it `eventually` / `always`) with
  finite `b`. The verdict for a point is produced once every point in its
  window `[t_j + a, t_j + b]` is known.

Both take amortized `O(1)` time per point, with memory bounded by the number
of points in the window.
-/

namespace Monitor.STL

/-! ## Since -/

/-- A point waiting to enter the window of a `since` operator. -/
structure PendingPt where
  seq : Nat
  t   : Float
  φ   : Float
  ψ   : Float
  deriving Inhabited

structure SeqVal where
  seq : Nat
  v   : Float
  deriving Inhabited

structure TimeVal where
  t : Float
  v : Float
  deriving Inhabited

/-- Incremental state for `φ S_[a,b] ψ`.

Let `m` be the newest point with `t_j - t_m ≥ a`. Points newer than `m` are
*pending*; points `i ≤ m` with `t_j - t_i ≤ b` are *in the window*. Then

  `ρ_j = min( max_{i in window} w_i , min_{k pending} φ_k )`
  where `w_i = min(ψ_i, min_{i<k≤m} φ_k)`.

* `pendMin` is a monotone (increasing) deque giving the sliding minimum of `φ`
  over pending points.
* `win` holds window candidates `(t_i, w_i)` with strictly decreasing `w`
  front-to-back. When a point `k` leaves `pending`, every candidate is capped by
  `φ_k` (only a prefix of the deque is affected, collapsed to its newest
  element) and `ψ_k` is appended, dropping dominated older candidates: an older
  candidate with `w ≤` a newer one's is never the maximum again since it
  receives the same caps and leaves the window first. -/
structure SinceState where
  a       : Float
  b       : Float
  nextSeq : Nat := 0
  pending : Deque PendingPt := {}
  pendMin : Deque SeqVal := {}
  win     : Deque TimeVal := {}
  deriving Inhabited

/-- Pop from the back while `p` holds for the back element. -/
@[specialize] partial def popBackWhile {α : Type} (d : Deque α) (p : α → Bool) : Deque α :=
  if d.backSat p then popBackWhile d.popBack p else d

/-- Pop from the front while `p` holds for the front element. -/
@[specialize] partial def popFrontWhile {α : Type} (d : Deque α) (p : α → Bool) : Deque α :=
  if d.frontSat p then popFrontWhile d.popFront p else d

namespace SinceState

/-- Cap all window candidates by `c`: the candidates with `w ≥ c` form a
prefix; collapse it to its newest element with value `c`. -/
private partial def capWindow (win : Deque TimeVal) (c : Float) : Deque TimeVal :=
  if win.frontSat (·.v ≥ c) then
    if win.secondSat (·.v ≥ c) then capWindow win.popFront c
    else win.modifyFront ({ · with v := c })
  else win

/-- Move pending points that are at least `a` old at time `t` into the window. -/
private partial def advance (a t : Float) (pending : Deque PendingPt)
    (pendMin : Deque SeqVal) (win : Deque TimeVal) :
    Deque PendingPt × Deque SeqVal × Deque TimeVal :=
  if h : pending.head < pending.buf.size then
    let p := pending.buf[pending.head]
    if t - p.t ≥ a then
      let pendMin := if pendMin.frontSat (·.seq == p.seq) then pendMin.popFront else pendMin
      -- Cap by `φ_p`, then add `p` as a candidate, dropping dominated older ones.
      let win := (popBackWhile (capWindow win p.φ) (·.v ≤ p.ψ)).pushBack ⟨p.t, p.ψ⟩
      advance a t pending.popFront pendMin win
    else (pending, pendMin, win)
  else (pending, pendMin, win)

/-- Feed the current point `(t, ρ(φ), ρ(ψ))` and return `ρ(φ S_[a,b] ψ)`. -/
def step (s : SinceState) (t φ ψ : Float) : SinceState × Float :=
  -- Destructure so that `s` is dead and the deques are updated in place.
  let { a, b, nextSeq := seq, pending, pendMin, win } := s
  let pending := pending.pushBack { seq, t, φ, ψ }
  let pendMin := (popBackWhile pendMin (·.v ≥ φ)).pushBack ⟨seq, φ⟩
  let (pending, pendMin, win) := advance a t pending pendMin win
  -- Evict candidates older than `b`.
  let win := popFrontWhile win (t - ·.t > b)
  let x := win.frontD (·.v) (-Float.inf)
  let y := pendMin.frontD (·.v) Float.inf
  ({ a, b, nextSeq := seq + 1, pending, pendMin, win }, min x y)

end SinceState


/-! ## Until -/

/-- A point fed to an `until` operator: its index, time and the robustness of
both operands there. -/
structure UEntry where
  idx : Nat
  t   : Float
  φ   : Float
  ψ   : Float
  deriving Inhabited

/-- Summary of a run of consecutive points `[l, r]`:
`best = max_{l ≤ i ≤ r} min(ψ_i, min_{l ≤ k < i} φ_k)` and
`minφ = min_{l ≤ k ≤ r} φ_k`. Summaries of adjacent runs combine
associatively, which is what makes the sliding window cheap. -/
structure UAgg where
  best : Float
  minφ : Float
  deriving Inhabited

namespace UAgg

/-- Summary of the empty run (the unit of `combine`). -/
def empty : UAgg := ⟨-Float.inf, Float.inf⟩

def single (e : UEntry) : UAgg := ⟨e.ψ, e.φ⟩

/-- Summary of run `x` followed by run `y`. -/
@[inline] def combine (x y : UAgg) : UAgg :=
  ⟨max x.best (min x.minφ y.best), min x.minφ y.minφ⟩

end UAgg

/-- A FIFO queue of `UEntry` that can summarize its contents (in queue order)
in `O(1)`: the classic two-stack sliding-window aggregation. `front` holds the
oldest entries with the newest of them first, each paired with the summary of
itself and everything after it in `front`; `back` holds the newest entries in
order, with their summary. -/
structure TwoStack where
  front   : Array (UEntry × UAgg) := #[]
  back    : Array UEntry := #[]
  backAgg : UAgg := .empty
  deriving Inhabited

namespace TwoStack

def isEmpty (q : TwoStack) : Bool := q.front.isEmpty && q.back.isEmpty

-- (Destructuring keeps the arrays uniquely referenced, so they update in place.)
def push (q : TwoStack) (e : UEntry) : TwoStack :=
  let { front, back, backAgg } := q
  { front, back := back.push e, backAgg := backAgg.combine (.single e) }

/-- The oldest entry. -/
def peek? (q : TwoStack) : Option UEntry :=
  match q.front.back? with
  | some (e, _) => some e
  | none => q.back[0]?

/-- Drop the oldest entry. -/
def pop (q : TwoStack) : TwoStack :=
  let { front, back, backAgg } := q
  if front.isEmpty then
    -- Move `back` over, newest first, accumulating summaries.
    let (front, _) := back.foldr (init := (front, UAgg.empty)) fun e (fr, acc) =>
      let acc := (UAgg.single e).combine acc
      (fr.push (e, acc), acc)
    { front := front.pop, back := back.shrink 0, backAgg := .empty }
  else { front := front.pop, back, backAgg }

/-- Summary of all entries, in queue order. -/
def summary (q : TwoStack) : UAgg :=
  match q.front.back? with
  | some (_, agg) => agg.combine q.backAgg
  | none => q.backAgg

end TwoStack

/-- An output of a node: its robustness `v` at point `idx` (time `t`). -/
structure Out where
  idx : Nat
  t   : Float
  v   : Float
  deriving Inhabited

/-- Incremental state for `φ U_[a,b] ψ` with finite `b`. For point `j`, let
`m_j` be the first point with `t ≥ t_j + a` and `e_j` the last with
`t ≤ t_j + b`. Then

  `ρ_j = min( min_{j ≤ k < m_j} φ_k ,
              max_{m_j ≤ i ≤ e_j} min(ψ_i, min_{m_j ≤ k < i} φ_k) )`.

Entries flow `pending` → `w2` (the window `[m_j, e_j]`, summarized by a
`TwoStack`) → `w1` (the points `[j, m_j)`, a monotone deque for the minimum of
`φ`) → dropped. Points are output in order, each once its window is complete:
the operands are known at every point in the window, and no point that has
not been created yet can still fall into it (`frontier`). Since the operands
may themselves lag (nested future operators), the times of points whose
operands are not known yet are tracked separately (`unreceived`). -/
structure UntilState where
  a        : Float
  b        : Float
  /-- Points received but not yet output: `(index, time)`. -/
  todo     : Deque SeqVal := {}
  pending  : Deque UEntry := {}
  w2       : TwoStack := {}
  /-- `(index, φ)`, increasing in `φ`. -/
  w1       : Deque SeqVal := {}
  /-- Points created but whose operands are not known yet: `(index, time)`. -/
  unreceived : Deque SeqVal := {}
  deriving Inhabited

namespace UntilState

/-- A new point exists (its operands may be known only later). -/
def notePoint (s : UntilState) (idx : Nat) (t : Float) : UntilState :=
  let { a, b, todo, pending, w2, w1, unreceived } := s
  { a, b, todo, pending, w2, w1, unreceived := unreceived.pushBack ⟨idx, t⟩ }

/-- Receive the operands at the next point. -/
def push (s : UntilState) (e : UEntry) : UntilState :=
  let { a, b, todo, pending, w2, w1, unreceived } := s
  { a, b, w2, w1, todo := todo.pushBack ⟨e.idx, e.t⟩, pending := pending.pushBack e,
    unreceived := unreceived.popFront }

private partial def fillW2 (hiT : Float) (pending : Deque UEntry) (w2 : TwoStack) :
    Deque UEntry × TwoStack :=
  if h : pending.head < pending.buf.size then
    let e := pending.buf[pending.head]
    if e.t ≤ hiT then fillW2 hiT pending.popFront (w2.push e) else (pending, w2)
  else (pending, w2)

private partial def drainW2 (j : Nat) (loT : Float) (w2 : TwoStack) (w1 : Deque SeqVal) :
    TwoStack × Deque SeqVal :=
  match w2.peek? with
  | some e =>
    if e.t < loT || e.idx < j then
      drainW2 j loT w2.pop ((popBackWhile w1 (·.v ≥ e.φ)).pushBack ⟨e.idx, e.φ⟩)
    else (w2, w1)
  | none => (w2, w1)

/-- Output every point whose window is complete, in order. No point created
later will have a time below `frontier`. -/
partial def drain (s : UntilState) (frontier : Float) (out : Array Out := #[]) :
    UntilState × Array Out :=
  let { a, b, todo, pending, w2, w1, unreceived } := s
  match todo.front? with
  | none => ({ a, b, todo, pending, w2, w1, unreceived }, out)
  | some ⟨j, tj⟩ =>
    let hiT := tj + b
    -- The first point with unknown operands (else: the first point not yet
    -- created) must lie beyond the window.
    let complete := match unreceived.front? with
      | some ⟨_, tn⟩ => tn > hiT
      | none => frontier > hiT
    if !complete then
      ({ a, b, todo, pending, w2, w1, unreceived }, out)
    else
      let (pending, w2) := fillW2 hiT pending w2
      let (w2, w1) := drainW2 j (tj + a) w2 w1
      let w1 := popFrontWhile w1 (·.seq < j)
      let v := min (w1.frontD (·.v) Float.inf) w2.summary.best
      drain { a, b, todo := todo.popFront, pending, w2, w1, unreceived }
        frontier (out.push ⟨j, tj, v⟩)

end UntilState

end Monitor.STL

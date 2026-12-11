/-!
# A simple array-backed double-ended queue

Supports amortized `O(1)` `pushBack`, `popBack`, `popFront`, and in-place
modification of the front element. Used by the STL monitor for sliding-window
min/max computations.

The deque is a purely functional value, but since it is backed by an `Array`,
operations are performed in place whenever the deque is used linearly.
-/

namespace Monitor.STL

structure Deque (α : Type) where
  /-- Backing storage; live elements are `buf[head:]`. -/
  buf  : Array α := #[]
  /-- Index of the front element in `buf`. -/
  head : Nat := 0
  deriving Inhabited

namespace Deque

variable {α : Type}

@[inline] def empty : Deque α := {}

@[inline] def size (d : Deque α) : Nat := d.buf.size - d.head

@[inline] def isEmpty (d : Deque α) : Bool := d.head ≥ d.buf.size

@[inline] def front? (d : Deque α) : Option α := d.buf[d.head]?

/-- The second element from the front, if any. -/
@[inline] def second? (d : Deque α) : Option α := d.buf[d.head + 1]?

@[inline] def back? (d : Deque α) : Option α :=
  if d.isEmpty then none else d.buf.back?

/-- `p` holds for the front element (`false` if empty). -/
@[inline] def frontSat (d : Deque α) (p : α → Bool) : Bool :=
  if h : d.head < d.buf.size then p d.buf[d.head] else false

/-- `p` holds for the second element from the front (`false` if absent). -/
@[inline] def secondSat (d : Deque α) (p : α → Bool) : Bool :=
  if h : d.head + 1 < d.buf.size then p d.buf[d.head + 1] else false

/-- `p` holds for the back element (`false` if empty). -/
@[inline] def backSat (d : Deque α) (p : α → Bool) : Bool :=
  if h : d.head < d.buf.size then p (d.buf[d.buf.size - 1]'(by omega)) else false

/-- The front element's image under `f`, or `dflt` if empty. -/
@[inline] def frontD {β : Type} (d : Deque α) (f : α → β) (dflt : β) : β :=
  if h : d.head < d.buf.size then f d.buf[d.head] else dflt

@[inline] def pushBack (d : Deque α) (x : α) : Deque α :=
  { d with buf := d.buf.push x }

@[inline] def popBack (d : Deque α) : Deque α :=
  if d.isEmpty then d else { d with buf := d.buf.pop }

/-- Drop the consumed prefix of the backing array once it dominates the live
part, keeping `popFront` amortized `O(1)` without unbounded memory growth. -/
@[inline] private def compact (d : Deque α) : Deque α :=
  if d.head ≥ d.buf.size then
    { buf := d.buf.shrink 0, head := 0 }
  else if d.head ≥ 64 && 2 * d.head ≥ d.buf.size then
    { buf := d.buf.extract d.head d.buf.size, head := 0 }
  else d

@[inline] def popFront (d : Deque α) : Deque α :=
  if d.isEmpty then d else compact { d with head := d.head + 1 }

@[inline] def modifyFront (d : Deque α) (f : α → α) : Deque α :=
  { d with buf := d.buf.modify d.head f }

def toArray (d : Deque α) : Array α := d.buf.extract d.head d.buf.size

end Deque
end Monitor.STL

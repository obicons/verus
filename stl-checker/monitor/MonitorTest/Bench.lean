import Monitor.STL
open Monitor.STL
def main : IO Unit := do
  let φ : Formula := .implies (.gt "brake" 0.5)
    (.and (.once ⟨0, 200⟩ (.lt "speed" 5)) (.since ⟨10, 100⟩ (.historically ⟨0, 0.5⟩ (.le ("speed" - "limit") 0)) (.gt "brake" 0.5)))
  let mut m ← IO.ofExcept (Monitor.create φ)
  let n := 1000000
  let start ← IO.monoNanosNow
  let mut sat := 0
  for k in [0:n] do
    let t := k.toFloat * 0.01
    let (name, v) := match k % 3 with
      | 0 => ("speed", (k % 17).toFloat)
      | 1 => ("brake", (k % 5).toFloat / 4)
      | _ => ("limit", 10)
    let (m', v?) ← IO.ofExcept (m.update t name v)
    m := m'
    sat := sat + (v?.filter (·.satisfied)).size
  let dt := (← IO.monoNanosNow) - start
  IO.println s!"{n} updates in {dt / 1000000} ms ({dt / n} ns/update), {sat} sat"

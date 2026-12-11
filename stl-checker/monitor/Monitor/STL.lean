import Monitor.STL.Deque
import Monitor.STL.Formula
import Monitor.STL.Window
import Monitor.STL.Online
import Monitor.STL.Parse

/-!
# Online Signal Temporal Logic monitoring

```
open Monitor.STL in
-- "If the brake is pressed, speed was below 5 at some point in the last 2 s."
let φ := Formula.implies (.gt "brake" 0.5) (.once (.upTo 2) (.lt "speed" 5))
let m ← IO.ofExcept (Monitor.create φ)
let (m, v?) ← IO.ofExcept (m.update 0.1 "speed" 12.0)
```

See `Monitor.STL.Online` for the semantics.
-/

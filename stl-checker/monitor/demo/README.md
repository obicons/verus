# Demo

One Python sensor publishes two random signals, `x` and `y`, every 0.5 s. The
monitor switches every minute, at random with equal weights, between

```
G ((x > 0) -> F[0,20] (x < 0))     # whenever x is positive, it turns negative within 20 s
G ((y > 0) -> F[0,20] (y < 0))     # the same for y
```

Each signal stays positive or negative for a random stretch: on every sample
its sign flips with probability 0.04. A stretch lasts 12.5 s on average, and
about one positive stretch in five lasts more than 20 s. That is a
violation.

## Run

```
docker compose up --build        # from this directory; first build takes a few minutes
```

Verdicts look like this:

```
monitor-1  | {"time":36.4,"robustness":-0.52,"satisfied":false,"formula":0}
sensor-1   | x=+4.17 (+ for 20.6s)  <-- positive for over 20 s   y=-2.27 (- for  3.1s)
```

* `time`: when the point the verdict is about was sampled, in seconds since
  the monitor started.
* `formula`: the index in `config/config.yaml`.
* `robustness`: how strongly the formula holds (> 0) or fails (< 0). For a
  violation it is minus the smallest value the signal took over the 20 s.

`F[0,20]` looks 20 s into the future, so each verdict arrives about 20 s after
its point. The top-level `G` means the formula is checked at every point.
The sensor's log marks positive stretches over 20 s with `<--`, so you can
match them up with the violations.

To see only violations, or only formula switches:

```
docker compose logs -f monitor | grep '"satisfied":false'
docker compose logs -f monitor | grep -E 'switched|monitoring'
```

## Things to try

* Edit `config/config.yaml` (weights, formulas), then reload it without
  restarting: `docker compose kill -s HUP monitor`.
* Make violations rarer or more common with `FLIP_PROBABILITY` in
  `docker-compose.yml`.
* Change `--period` in `docker-compose.yml`. A switch starts the new formula
  from a fresh history, and verdicts still waiting for their 20 s window when
  the switch happens are dropped. So periods much shorter than 20 s yield
  few verdicts.

`docker compose down` stops everything.

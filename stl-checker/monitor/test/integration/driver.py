"""Integration test driver: plays sensors against a running monitor.

  driver.py drive MONITOR_ADDR MY_HOSTNAME       # main scenario (see run.sh)
  driver.py check < monitor-stdout               # verify its verdicts
  driver.py switching MONITOR_ADDR MY_HOSTNAME   # stream for the switching test
  driver.py check-switching < monitor-stdout

Main scenario configuration (see run.sh):
  initially:            (brake > 0.5 -> speed < 5) && historically speed >= 0
  after reload (SIGHUP): speed < 0 && brake > 0.5
"""
import json, os, queue, sys, threading, time
from concurrent import futures

import grpc
from stlmonitor.v1 import registration_pb2 as reg, registration_pb2_grpc as reg_grpc
from stlmonitor.v1 import sensor_pb2 as sen, sensor_pb2_grpc as sen_grpc

# Expected robustness of each verdict, in order (see `drive`).
EXPECTED = [0.5, -0.5, 2.0, -1.0, -1.0, 0.5, 0.5]


class FakeSensor(sen_grpc.SensorServicer):
    def __init__(self, sensor_id, port, initial):
        self.id, self.port, self.values = sensor_id, port, dict(initial)
        self.subs, self.lock = [], threading.Lock()
        self.subscribed, self.cancelled = threading.Event(), threading.Event()
        self.server = grpc.server(futures.ThreadPoolExecutor(8))
        sen_grpc.add_SensorServicer_to_server(self, self.server)
        self.server.add_insecure_port(f"0.0.0.0:{port}")
        self.server.start()

    def Subscribe(self, request, context):
        if request.sensor_id and request.sensor_id != self.id:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "wrong sensor")
        q = queue.Queue()
        with self.lock:
            q.put(dict(self.values))  # current values first
            self.subs.append(q)
        context.add_callback(self.cancelled.set)
        self.subscribed.set()
        try:
            while context.is_active():
                try:
                    vals = q.get(timeout=0.1)
                except queue.Empty:
                    continue
                yield sen.Snapshot(samples=[sen.Sample(signal=k, value=v) for k, v in vals.items()])
        finally:
            with self.lock:
                self.subs.remove(q)

    def send(self, **vals):
        with self.lock:
            self.values.update(vals)
            for q in self.subs:
                q.put(vals)


def expect_code(what, fn, code):
    try:
        fn()
    except grpc.RpcError as e:
        assert e.code() == code, f"{what}: expected {code}, got {e.code()}: {e.details()}"
        print(f"ok   {what} -> {code.name}")
        return
    raise AssertionError(f"{what}: expected {code}, call succeeded")


def wait(event, what, timeout=10):
    assert event.wait(timeout), f"timed out waiting for {what}"
    event.clear()


def handshake(name):
    """Ask run.sh to do something to the monitor (it watches our stdout) and
    wait until it creates /tmp/<name>."""
    print(f"REQUEST {name}", flush=True)
    deadline = time.time() + 60
    while not os.path.exists(f"/tmp/{name}"):
        assert time.time() < deadline, f"timed out waiting for {name}"
        time.sleep(0.1)


def drive(monitor, me):
    stub = reg_grpc.RegistrationStub(grpc.insecure_channel(monitor))
    grpc.channel_ready_future(grpc.insecure_channel(monitor)).result(timeout=30)

    def register(sensor_id, port, *signals):
        return stub.Register(reg.RegisterRequest(
            sensor_id=sensor_id, address=f"{me}:{port}",
            signals=[reg.SignalDescriptor(name=s) for s in signals]), timeout=5)

    speed = FakeSensor("speed-sensor", 6001, {"speed": 10.0})
    brake = FakeSensor("brake-sensor", 6002, {"brake": 0.0})
    pause = lambda: time.sleep(0.3)  # keep cross-sensor arrival order deterministic

    # Error cases.
    expect_code("register without signals",
                lambda: stub.Register(reg.RegisterRequest(sensor_id="x", address=f"{me}:1"), timeout=5),
                grpc.StatusCode.INVALID_ARGUMENT)
    expect_code("register unresolvable host",
                lambda: stub.Register(reg.RegisterRequest(
                    sensor_id="x", address="no-such-host.invalid:1",
                    signals=[reg.SignalDescriptor(name="x")]), timeout=5),
                grpc.StatusCode.INVALID_ARGUMENT)
    expect_code("register malformed address",
                lambda: stub.Register(reg.RegisterRequest(
                    sensor_id="x", address="sensors",
                    signals=[reg.SignalDescriptor(name="x")]), timeout=5),
                grpc.StatusCode.INVALID_ARGUMENT)
    expect_code("register duplicate signal names",
                lambda: register("x", 1, "x", "x"), grpc.StatusCode.INVALID_ARGUMENT)
    expect_code("unregister unknown sensor",
                lambda: stub.Unregister(reg.UnregisterRequest(sensor_id="nope"), timeout=5),
                grpc.StatusCode.NOT_FOUND)

    # Scenario.
    register("speed-sensor", 6001, "speed")
    wait(speed.subscribed, "speed subscription"); pause()  # speed=10, no verdict yet
    expect_code("register signal owned by another sensor",
                lambda: register("other", 6002, "speed"), grpc.StatusCode.ALREADY_EXISTS)
    register("brake-sensor", 6002, "brake")
    wait(brake.subscribed, "brake subscription"); pause()   # verdict 0.5
    brake.send(brake=1.0); pause()                          # verdict -0.5
    speed.send(speed=3.0); pause()                          # verdict 2
    speed.send(speed=-1.0); pause()                         # verdict -1

    stub.Unregister(reg.UnregisterRequest(sensor_id="speed-sensor"), timeout=5)
    wait(speed.cancelled, "speed subscription cancelled")
    print("ok   unregister cancels the subscription")
    speed.send(speed=100.0); pause()                        # not subscribed: no verdict

    register("speed-sensor", 6001, "speed")                 # re-register: initial speed=100
    wait(speed.subscribed, "speed re-subscription"); pause()  # verdict -1 (historically)

    # New configuration `speed < 0 && brake > 0.5`. brake (=1) is not sent
    # again: the new formula must start from the current values.
    handshake("reload")
    speed.send(speed=-2.0); pause()                         # verdict min(2, 0.5) = 0.5
    # An invalid configuration is rejected and the current one kept.
    handshake("bad-reload")
    speed.send(speed=-3.0); pause()                         # verdict min(3, 0.5) = 0.5
    print("drive done")


def switching(monitor, me, seconds=5.0):
    """Stream speed=1 every 10 ms. With `speed >= 0` (formula 0) every verdict
    is +1, with `speed < 0` (formula 1) it is -1."""
    stub = reg_grpc.RegistrationStub(grpc.insecure_channel(monitor))
    grpc.channel_ready_future(grpc.insecure_channel(monitor)).result(timeout=30)
    s = FakeSensor("s", 6001, {"speed": 1.0})
    stub.Register(reg.RegisterRequest(sensor_id="s", address=f"{me}:6001",
                  signals=[reg.SignalDescriptor(name="speed")]), timeout=5)
    wait(s.subscribed, "subscription")
    end = time.time() + seconds
    while time.time() < end:
        s.send(speed=1.0)
        time.sleep(0.01)
    print("switching done")


def check_switching(lines):
    verdicts = [json.loads(l) for l in lines if l.startswith("{")]
    assert len(verdicts) > 200, f"too few verdicts: {len(verdicts)}"
    for v in verdicts:
        assert v["robustness"] == (1.0 if v["formula"] == 0 else -1.0), f"mislabelled: {v}"
    times = [v["time"] for v in verdicts]
    assert times == sorted(times), "timestamps must be non-decreasing"
    f0 = sum(v["formula"] == 0 for v in verdicts) / len(verdicts)
    print(f"formula 0 share: {f0:.2f} (weights 3:1 -> 0.75) over {len(verdicts)} verdicts")
    assert 0.55 <= f0 <= 0.92, "share far from the weights"
    print("ok   switching follows the weights")


def check(lines):
    verdicts = []
    for line in lines:
        try:
            v = json.loads(line)
        except ValueError:
            continue
        if isinstance(v, dict) and "robustness" in v:
            verdicts.append(v)
    got = [v["robustness"] for v in verdicts]
    print("verdicts:", got)
    assert got == EXPECTED, f"expected {EXPECTED}"
    assert all(v["formula"] == 0 for v in verdicts)
    times = [v["time"] for v in verdicts]
    assert times == sorted(times), "timestamps must be non-decreasing"
    assert all(v["satisfied"] == (v["robustness"] >= 0) for v in verdicts)
    print("ok   verdicts match")


if __name__ == "__main__":
    import os, traceback
    def watchdog():
        print("FAIL: driver timed out", flush=True)
        os._exit(1)
    threading.Timer(120, watchdog).start()
    try:
        mode = sys.argv[1]
        if mode == "drive":
            drive(sys.argv[2], sys.argv[3])
        elif mode == "switching":
            switching(sys.argv[2], sys.argv[3])
        elif mode == "check-switching":
            check_switching(sys.stdin.read().splitlines())
        else:
            check(sys.stdin.read().splitlines())
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)  # gRPC server threads would otherwise keep us alive
    sys.stdout.flush()
    os._exit(0)

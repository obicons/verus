"""Demo sensor: publishes two random signals, x and y, to the STL monitor.

Each signal is positive or negative for a random stretch of time: on every
sample its sign flips with probability FLIP_PROBABILITY, and its magnitude is
drawn uniformly from [0.5, 5]. With the defaults (a sample every 0.5 s, flip
probability 0.04) a stretch lasts 12.5 s on average and about one positive
stretch in five lasts longer than 20 s, which violates
G ((x > 0) -> F[0,20] (x < 0)).

The sensor serves stlmonitor.v1.Sensor and registers itself with the
monitor's Registration service, registering again whenever the monitor is not
subscribed (e.g. it started later or restarted).
"""
import os, queue, random, threading, time
from concurrent import futures

import grpc
from stlmonitor.v1 import registration_pb2 as reg, registration_pb2_grpc as reg_grpc
from stlmonitor.v1 import sensor_pb2 as sen, sensor_pb2_grpc as sen_grpc

MONITOR = os.environ.get("MONITOR_ADDRESS", "monitor:50051")
SENSOR_ID = os.environ.get("SENSOR_ID", "demo-sensor")
ADDRESS = os.environ.get("SENSOR_ADDRESS", "sensor:6000")
PORT = int(ADDRESS.rsplit(":", 1)[1])
PERIOD = float(os.environ.get("SAMPLE_PERIOD", "0.5"))
FLIP = float(os.environ.get("FLIP_PROBABILITY", "0.04"))
SIGNALS = ["x", "y"]


class Sensor(sen_grpc.SensorServicer):
    def __init__(self):
        self.lock = threading.Lock()
        self.current = {}
        self.subscribers = []

    def Subscribe(self, request, context):
        if request.sensor_id and request.sensor_id != SENSOR_ID:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "wrong sensor")
        q = queue.Queue()
        with self.lock:
            if self.current:
                q.put(dict(self.current))  # current values first
            self.subscribers.append(q)
        print("monitor subscribed", flush=True)
        try:
            while context.is_active():
                try:
                    values = q.get(timeout=0.5)
                except queue.Empty:
                    continue
                yield sen.Snapshot(samples=[sen.Sample(signal=k, value=v)
                                            for k, v in values.items()])
        finally:
            with self.lock:
                self.subscribers.remove(q)
            print("monitor unsubscribed", flush=True)

    def publish(self, values):
        with self.lock:
            self.current.update(values)
            for q in self.subscribers:
                q.put(values)

    def subscribed(self):
        with self.lock:
            return bool(self.subscribers)


def generate(sensor):
    sign = {s: random.choice([-1, 1]) for s in SIGNALS}
    since = {s: time.monotonic() for s in SIGNALS}  # start of the current stretch
    while True:
        now = time.monotonic()
        values, notes = {}, []
        for s in SIGNALS:
            if random.random() < FLIP:
                sign[s] = -sign[s]
                since[s] = now
            values[s] = sign[s] * random.uniform(0.5, 5.0)
            run = now - since[s]
            mark = "  <-- positive for over 20 s" if sign[s] > 0 and run > 20 else ""
            notes.append(f"{s}={values[s]:+5.2f} ({'+' if sign[s] > 0 else '-'} for {run:4.1f}s){mark}")
        sensor.publish(values)
        print("   ".join(notes), flush=True)
        time.sleep(PERIOD)


def keep_registered(sensor):
    stub = reg_grpc.RegistrationStub(grpc.insecure_channel(MONITOR))
    request = reg.RegisterRequest(
        sensor_id=SENSOR_ID, address=ADDRESS,
        signals=[reg.SignalDescriptor(name=s, description="random demo signal")
                 for s in SIGNALS])
    while True:
        if not sensor.subscribed():
            try:
                stub.Register(request, timeout=5)
                print(f"registered with {MONITOR} as {SENSOR_ID} at {ADDRESS}", flush=True)
            except grpc.RpcError as e:
                print(f"registration failed ({e.code().name}), retrying", flush=True)
        time.sleep(3)


def main():
    sensor = Sensor()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    sen_grpc.add_SensorServicer_to_server(sensor, server)
    server.add_insecure_port(f"0.0.0.0:{PORT}")
    server.start()
    threading.Thread(target=generate, args=(sensor,), daemon=True).start()
    keep_registered(sensor)


if __name__ == "__main__":
    main()

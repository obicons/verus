#!/bin/sh
# End-to-end test: the Lean monitor in one container, Python sensors in another.
set -eu
cd "$(dirname "$0")/../.."

NET=stl-it-net
MON=stl-it-monitor
DRV=stl-it-sensors
CFG=/etc/stl/config.yaml
TMP=$(mktemp -d)
cleanup() {
  docker rm -f "$MON" "$DRV" >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
}
trap 'cleanup; rm -rf "$TMP"' EXIT
cleanup

docker build -q -f docker/Dockerfile -t stl-monitor . >/dev/null
docker build -q -f test/integration/Dockerfile -t stl-it-sensors . >/dev/null
docker network create "$NET" >/dev/null

# Start the monitor with the configuration file $1 and period $2.
start_monitor() {
  docker create --name "$MON" --network "$NET" stl-monitor \
    --listen-address 0.0.0.0:50051 --configuration-file "$CFG" --period "$2" >/dev/null
  docker cp "$1" "$MON:$CFG"
  docker start "$MON" >/dev/null
}

# Wait until `docker logs $1` contains $2.
wait_log() {
  for _ in $(seq 1 300); do
    docker logs "$1" 2>&1 | grep -q -- "$2" && return 0
    sleep 0.1
  done
  echo "timed out waiting for '$2' in $1"; return 1
}

# Replace the configuration file and send SIGHUP.
reload() {
  docker cp "$1" "$MON:$CFG"
  docker kill --signal HUP "$MON" >/dev/null
}

show_monitor_log() { echo "--- monitor stderr"; docker logs "$MON" 2>&1 >/dev/null | sed 's/^/  /'; }

status=0

echo "=== scenario: registration, verdicts, reload"
cat > "$TMP/initial.yaml" <<'YAML'
- formula: (brake > 0.5 -> speed < 5) && historically speed >= 0
  weight: 1
YAML
cat > "$TMP/reloaded.yaml" <<'YAML'
- formula: speed < 0 && brake > 0.5
  weight: 1
YAML
printf -- '- formula: speed <\n  weight: 1\n' > "$TMP/invalid.yaml"
start_monitor "$TMP/initial.yaml" 3600
docker run -d --name "$DRV" --hostname sensors --network "$NET" stl-it-sensors \
  drive "$MON:50051" sensors >/dev/null
{
  wait_log "$DRV" "REQUEST reload"
  reload "$TMP/reloaded.yaml"
  wait_log "$MON" "configuration reloaded"
  docker exec "$DRV" touch /tmp/reload
  wait_log "$DRV" "REQUEST bad-reload"
  reload "$TMP/invalid.yaml"
  wait_log "$MON" "configuration reload failed"
  docker exec "$DRV" touch /tmp/bad-reload
} || status=$?
drv_status=$(docker wait "$DRV")
docker logs "$DRV" 2>&1 | grep -v '^REQUEST'
[ "$drv_status" -eq 0 ] || status=1
sleep 1
show_monitor_log
if [ "$status" -eq 0 ]; then
  docker logs "$MON" 2>/dev/null | docker run -i --rm stl-it-sensors check || status=$?
fi
# SIGTERM exits promptly (the monitor is PID 1 in its container).
docker stop -t 5 "$MON" >/dev/null
docker logs "$MON" 2>&1 | grep -q "exiting on signal" \
  && echo "ok   SIGTERM exits" || { echo "FAIL: no clean exit on SIGTERM"; status=1; }
cleanup; docker network create "$NET" >/dev/null

echo "=== scenario: weighted switching"
cat > "$TMP/switching.yaml" <<'YAML'
- formula: speed >= 0
  weight: 3
- formula: speed < 0
  weight: 1
YAML
start_monitor "$TMP/switching.yaml" 0.05
docker run --name "$DRV" --hostname sensors --network "$NET" stl-it-sensors \
  switching "$MON:50051" sensors || status=$?
echo "  switches logged: $(docker logs "$MON" 2>&1 | grep -c 'switched to formula')"
if [ "$status" -eq 0 ]; then
  docker logs "$MON" 2>/dev/null | docker run -i --rm stl-it-sensors check-switching || status=$?
fi

[ "$status" -eq 0 ] && echo "PASS" || echo "FAIL"
exit "$status"

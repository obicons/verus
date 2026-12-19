#!/bin/sh
# Install this checkout's environment; no other project's venv is used.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -gt 0 ]; then echo 'Usage: ./setup.sh' >&2; exit 2; fi
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64|Darwin-arm64) ;;
  *) echo 'The pinned nuXmv releases are for Linux x86-64 and macOS arm64 (tools/nuxmv/manifest.json).' >&2; exit 1 ;;
esac
python=${PYTHON:-python3}
"$python" -c 'import sys; assert sys.version_info >= (3, 12), "Python 3.12 or newer is required"'
if ! command -v g++ >/dev/null 2>&1; then
  if ! command -v apt-get >/dev/null 2>&1; then
    echo 'g++ is required. Install a C++17-capable g++ compiler with your system package manager (macOS: xcode-select --install), then rerun ./setup.sh.' >&2
    exit 1
  fi
  if [ "$(id -u)" = 0 ]; then
    apt-get update
    apt-get install -y g++
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y g++
  else
    echo 'Installing g++ requires root privileges or sudo. Install g++, then rerun ./setup.sh.' >&2
    exit 1
  fi
fi
if ! printf '#include <array>\nint main() { std::array<int, 1> values{0}; return values[0]; }\n' |
     g++ -std=c++17 -x c++ -fsyntax-only -; then
  echo 'The g++ compiler cannot compile C++17 with the standard library. Repair the compiler installation, then rerun ./setup.sh.' >&2
  exit 1
fi
printf 'C++17 compiler: %s\n' "$(command -v g++)"
"$python" -m venv --without-pip "$root/.venv"
python="$root/.venv/bin/python"
pip_wheel="$root/tools/bootstrap/pip-26.1.2-py3-none-any.whl"
PYTHONPATH="$pip_wheel" "$python" -m pip install --no-index "$pip_wheel"
"$python" "$root/tools/install_nuxmv.py"
"$python" -m pip install -r "$root/requirements.txt"
"$python" "$root/pipeline.py" --check
printf '\nSetup complete. Run .venv/bin/python pipeline.py from the repository root.\n'

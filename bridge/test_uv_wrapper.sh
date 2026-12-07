#!/usr/bin/env bash
# Test of the uv wrapper in bridge/setup_pod.sh with a fake uv, a fake fetch_wheels.py and a fake venv.
# The functions are exported the way setup_pod.sh does it and called from a child bash under set -u,
# as the engine's setup.sh calls them. Nothing is downloaded and no engine is needed:
#   bash bridge/test_uv_wrapper.sh bridge/setup_pod.sh
# It reads the functions out of the script by their first line, so a renamed function shows up as a failure.
# On 2026-12-07 it found two faults in the wrapper on the pod: a failed uv call reported as success,
# and an invalid variable expansion. Runs on Linux and macOS.
set -u
script=$1
T=/tmp/uvt
rm -rf "$T"; mkdir -p "$T/bin" "$T/engine/.venv/bin" "$T/wh"
cat > "$T/bin/uv" <<'EOF'
#!/bin/bash
echo "uv $*" >> /tmp/uvt/calls.log
if [ "$1 $2" = "pip compile" ]; then
  out=""; prev=""
  for a in "$@"; do [ "$prev" = "-o" ] && out=$a; prev=$a; done
  printf 'lock-version = "1.0"\n[[packages]]\nname = "torch"\nversion = "2.8.0+cu128"\nwheels = [{ url = "https://download-r2.pytorch.org/x/torch-2.8.0%%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl", hashes = { sha256 = "%064d" } }]\n' 1 > "$out"
fi
exit 0
EOF
cat > "$T/fetch_wheels.py" <<'EOF'
import sys
print("fetch_wheels.py " + " ".join(sys.argv[1:]))
EOF
printf '#!/bin/bash\nexit 0\n' > "$T/engine/.venv/bin/python"
chmod +x "$T/bin/uv" "$T/engine/.venv/bin/python"
# macOS has no timeout. The wrapper calls it, so the test gets one that strips the options and runs the command.
if ! command -v timeout >/dev/null; then
  cat > "$T/bin/timeout" <<'EOF'
#!/bin/bash
while [ $# -gt 0 ]; do case "$1" in -k) shift 2 ;; -*) shift ;; *) break ;; esac; done
shift   # the duration
exec "$@"
EOF
  chmod +x "$T/bin/timeout"
fi

export PATH="$T/bin:$PATH"
# Shell variables of setup_pod.sh, not exported by hand: the script's own lines export them.
HERE="$T"; ENGINE="$T/engine"; WHEELS="$T/wh"
hf() { :; }   # not under test; setup_pod.sh exports it in the same line as the others
take() { sed -n "$1" "$script"; }
eval "$(take '/^one_at_a_time() {/,/^}/p;/^WHEELS=/p;/^WHEELS_MIRROR=/p;/^uv() {/,/^}/p')"
eval "$(take '/^from_wheelhouse() {/,/^}/p;/^export HERE ENGINE/p;/^export -f/p')"
run() { bash -c "set -euo pipefail; uv $*; echo \"  -> exit \$?\"" 2>&1 | sed "s#$T#\$T#g"; }
: > "$T/calls.log"
echo "--- a: the PyTorch step"; run pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
echo "    req.txt: $(tr '\n' ' ' < "$T/wh/req.txt" 2>/dev/null)"
echo "--- b: another install, untouched"; run pip install -q -r requirements.txt
echo "--- c: venv, untouched"; run venv -q --python 3.12 .venv
echo "--- d: other index, untouched"; run pip install -q x --index-url https://example.com/simple/x
echo "--- e: failing fetch falls back to the plain command"
printf 'import sys\nsys.exit(3)\n' > "$T/fetch_wheels.py"
run pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
echo "--- all uv calls"; cat "$T/calls.log" | cut -c1-230
rm -rf "$T"

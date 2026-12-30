#!/usr/bin/env bash
# Pod setup for this project: the engine's own setup.sh, with the weights fetched from ModelScope and
# the engine's files fetched one by one.
#
# Why: from the pod, Hugging Face downloads run at about 0.17 MB/s, which is about 30 hours for the
# 18.7 GB of weights. ModelScope serves the same files at about 8 MB/s. On 2026-12-07 the sha256 of
# every large file was compared between the two sites and they match, and the small config files
# were compared byte for byte. GitHub is slow from the pod as well: see fetch_engine.py.
#
# How: `hf download` is replaced by a shell function for the duration of setup.sh, and the engine's
# files come from fetch_engine.py, checked against the GitHub API. Everything else in setup.sh
# (Python 3.12 via uv, PyTorch 2.8 cu128, the warm-up) runs unmodified.
#
# On the Mac, in the repository root:
#   scp bridge/setup_pod.sh bridge/fetch_engine.py bridge/fetch_wheels.py bridge/record_chunks.py penelopeia-pod:~/
# On the pod, in two tmux panes (or as two jobs of bridge/pod_job.sh from the Mac):
#   bash ~/setup_pod.sh --weights 2>&1 | tee ~/g1/weights.log   # the 18.7 GB; 30 min 33 s measured
#   bash ~/setup_pod.sh             2>&1 | tee ~/g1/setup.log    # the rest; waits for the weights
# The second can start at once: its weight download waits for the first, then finds every file there.
#
# Both can be rerun after an interruption: files that are complete are kept.
#
# Check the download path without a GPU or the engine:
#   bash bridge/setup_pod.sh --selftest
#
# Run through to the end on the pod on 2026-12-07, on the seventh attempt; the first six ended in
# changes to this script. Measured then: the weights 18.7 GB in 30 min 33 s, the PyTorch wheels
# 3.95 GB in 5 min 43 s, the last setup.sh with every download already done in 10 min 32 s. The logs
# are in data/metrics/2026-12-07_G1/. A clean run from an empty disk has not been timed; estimated
# at about 50 minutes. The --selftest path was run on the Mac.
set -euo pipefail

ENGINE=${ENGINE:-$HOME/lingbot-world-v2-realtime}
# The commit bridge/record_chunks.py and the local source snapshot were written against.
COMMIT=${COMMIT:-89e8b7f66aa835100aac2a7c96d1397021accd22}
HERE=$(cd "$(dirname "$0")" && pwd)
FETCH="$HERE/fetch_engine.py"
# apt on the pod: empty leaves /etc/apt/sources.list alone.
UBUNTU_MIRROR=${UBUNTU_MIRROR-https://mirrors.tuna.tsinghua.edu.cn/ubuntu}

# Run a command under an exclusive lock, when the system has flock.
one_at_a_time() {
  local lock=$1
  shift
  if command -v flock >/dev/null; then flock "$lock" "$@"; else "$@"; fi
}

# Everything setup.sh installs, it installs with `uv`, so it gets this function instead of the binary.
#   - The PyTorch step (`pip install ... --index-url https://download.pytorch.org/whl/...`) does not
#     download with uv at all: `uv pip compile` resolves it into pylock.toml, the exact wheels and
#     their sha256; fetch_wheels.py brings them in with one curl each; uv installs from that
#     directory with --no-index. On 2026-12-07 uv kept every download on one long-lived connection,
#     and that connection kept collapsing: the same five nvidia wheels sat at a few hundred KB/s, or
#     at nothing, through five tries, while a new connection to the same file moved at 11 MB/s.
#   - Every other uv call runs as it is, with the PyTorch hosts beside the proxy (from this pod
#     pypi.nvidia.cn, where pypi.nvidia.com redirects to, came at 0.8 MB/s through the proxy and
#     11.2 MB/s beside it), and a try that has not ended after UV_TRY_S seconds is killed and starts
#     over, up to 4 tries: the cache keeps every wheel that finished.
WHEELS=${WHEELS:-$HOME/g1/wheelhouse}
# Wheels that the index lists under files.pythonhosted.org (0.3 MB/s through the pod's proxy) are
# taken from the Tsinghua mirror, which serves the same path.
WHEELS_MIRROR=${WHEELS_MIRROR-https://files.pythonhosted.org/=https://pypi.tuna.tsinghua.edu.cn/}

uv() {
  local real try=0 code bypass=".nvidia.com,.nvidia.cn,.pytorch.org"
  real=$(type -ap uv | head -n 1) || { echo "setup_pod.sh: uv is not on PATH" >&2; return 127; }
  export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$bypass" no_proxy="${no_proxy:+$no_proxy,}$bypass"
  local args=("$@")
  if [ -f "$HERE/fetch_wheels.py" ] && from_wheelhouse "$real" "$@"; then
    args=(${REPLY[@]+"${REPLY[@]}"})
  fi
  while true; do
    if timeout -k 15 "${UV_TRY_S:-1200}" "$real" "${args[@]}"; then
      return 0
    else
      code=$?
    fi
    try=$((try + 1))
    if [ "$try" -ge 4 ]; then
      echo "setup_pod.sh: uv ${args[*]} failed after $try tries, last exit code $code" >&2
      return "$code"
    fi
    echo "setup_pod.sh: uv ${args[*]} ended with $code on try $try; trying again, finished wheels are cached" >&2
    sleep 5
  done
}

# For `pip install REQ... --index-url https://download.pytorch.org/whl/...` (setup.sh's PyTorch step):
# fills WHEELS and sets REPLY to the same command with `--no-index --find-links WHEELS` in place of
# the index. Returns 1, leaving the command alone, when it is any other command or when the
# wheelhouse cannot be filled: uv then downloads itself, as upstream does.
from_wheelhouse() {
  REPLY=()
  local real=$1
  shift
  local i j index_url="" python="$ENGINE/.venv/bin/python"
  local reqs=()
  for ((i = 3; i <= $#; i++)); do
    if [ "${!i}" = "--index-url" ]; then j=$((i + 1)); index_url="${!j}"; fi
  done
  case "$index_url" in https://download.pytorch.org/whl/*) ;; *) return 1 ;; esac
  for ((i = 3; i <= $#; i++)); do
    case "${!i}" in
      --index-url) i=$((i + 1)) ;;
      -*) ;;
      *) reqs+=("${!i}") ;;
    esac
  done
  [ -x "$python" ] || return 1
  mkdir -p "$WHEELS"
  printf '%s\n' "${reqs[@]}" > "$WHEELS/req.txt"
  echo "== PyTorch wheels: uv resolves, curl downloads, sha256 from the lock =="
  if "$real" pip compile "$WHEELS/req.txt" --index-url "$index_url" --python "$python" \
       --format pylock.toml --no-header --no-annotate -o "$WHEELS/pylock.toml" \
     && python3 "$HERE/fetch_wheels.py" --lock "$WHEELS/pylock.toml" --out "$WHEELS" \
       --mirror "$WHEELS_MIRROR"; then
    for ((i = 1; i <= $#; i++)); do
      if [ "${!i}" = "--index-url" ]; then
        REPLY=("${@:1:i - 1}" --no-index --find-links "$WHEELS" "${@:i + 2}")
        return 0
      fi
    done
  fi
  echo "setup_pod.sh: the wheelhouse did not fill; uv downloads this step itself" >&2
  return 1
}

# `hf download REPO [FILE...] --local-dir DIR`, served by ModelScope instead of Hugging Face.
hf() {
  if [ "${1:-}" != "download" ]; then
    echo "setup_pod.sh: this stand-in only implements 'hf download', got: $*" >&2
    return 2
  fi
  shift
  local repo="" dir="" files=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --local-dir) dir="$2"; shift 2 ;;
      -*) echo "setup_pod.sh: unexpected flag in hf download: $1" >&2; return 2 ;;
      *) if [ -z "$repo" ]; then repo="$1"; else files+=("$1"); fi; shift ;;
    esac
  done
  if [ -z "$repo" ] || [ -z "$dir" ]; then
    echo "setup_pod.sh: hf download needs a repository and --local-dir" >&2
    return 2
  fi
  # --weights and setup.sh's own downloads can overlap: one writer per directory at a time.
  mkdir -p "$dir"
  one_at_a_time "$dir/.download.lock" python3 - "$repo" "$dir" "${files[@]}" <<'PY'
import hashlib, json, os, sys, time, urllib.request

repo, out = sys.argv[1], sys.argv[2]
wanted = sys.argv[3:]
SKIP = ("README.md", "configuration.json")   # ModelScope's own metadata, not model files

url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
with urllib.request.urlopen(url, timeout=60) as r:
    listed = [f for f in json.load(r)["Data"]["Files"] if f["Type"] == "blob"]
by_path = {f["Path"]: f for f in listed}
if not wanted:   # the whole repository, as `hf download REPO` would
    wanted = sorted(p for p in by_path if not p.startswith((".", "assets/")) and p not in SKIP)
missing = [p for p in wanted if p not in by_path]
if missing:
    sys.exit(f"not on ModelScope: {missing}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


print(f"== weights of {repo} from ModelScope -> {out} ==", flush=True)
t_all = time.time()
for p in wanted:
    f = by_path[p]
    dest = os.path.join(out, p)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == f["Size"]:
        print(f"  have  {p} ({f['Size'] / 1e6:.1f} MB)")
        continue
    t0, done = time.time(), 0
    print(f"  fetch {p} ({f['Size'] / 1e6:.1f} MB)", flush=True)
    part = dest + ".part"
    with urllib.request.urlopen(f"https://www.modelscope.cn/models/{repo}/resolve/master/{p}",
                                timeout=120) as r, open(part, "wb") as w:
        for block in iter(lambda: r.read(1 << 20), b""):
            w.write(block)
            done += len(block)
    if done != f["Size"]:
        sys.exit(f"size mismatch for {p}: got {done}, expected {f['Size']}")
    # ModelScope's Sha256 field is the file's sha256 for LFS files (it equals Hugging Face's).
    if f.get("IsLFS") and f.get("Sha256") and sha256(part) != f["Sha256"].lower():
        sys.exit(f"sha256 mismatch for {p}")
    os.replace(part, dest)
    print(f"        {done / 1e6:.1f} MB in {time.time() - t0:.0f} s "
          f"({done / 1e6 / max(time.time() - t0, 1e-6):.1f} MB/s)", flush=True)
print(f"== {sum(by_path[p]['Size'] for p in wanted) / 1e9:.2f} GB in {time.time() - t_all:.0f} s ==")
PY
}

if [ "${1:-}" = "--selftest" ]; then
  d=$(mktemp -d)
  echo "== selftest: two small files of the 14B repository, then the same call again =="
  hf download robbyant/lingbot-world-v2-14b-causal-fast config.json google/umt5-xxl/special_tokens_map.json --local-dir "$d/w"
  hf download robbyant/lingbot-world-v2-14b-causal-fast config.json google/umt5-xxl/special_tokens_map.json --local-dir "$d/w"
  ls -la "$d/w" "$d/w/google/umt5-xxl" | grep -v -E '^total|^d'
  rm -rf "$d"
  exit 0
fi

if [ "${1:-}" = "--weights" ]; then
  # The same two downloads the engine's setup.sh makes, to start them before it gets to that step.
  hf download robbyant/lingbot-world-v2-1.3b-causal-fast --local-dir "$ENGINE/weights/lingbot-world-v2-1.3b-causal-fast"
  hf download robbyant/lingbot-world-v2-14b-causal-fast \
    Wan2.1_VAE.pth config.json models_t5_umt5-xxl-enc-bf16.pth \
    google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json \
    google/umt5-xxl/special_tokens_map.json google/umt5-xxl/spiece.model \
    --local-dir "$ENGINE/weights/lingbot-world-v2-14b-causal-fast"
  exit 0
fi

pkgs=()
command -v git >/dev/null || pkgs+=(git)                # the engine's warm worker fingerprints the code with it
ldconfig -p | grep -q 'libGL\.so\.1' || pkgs+=(libgl1)  # opencv-python, in the engine's requirements, needs it to import
command -v g++ >/dev/null || pkgs+=(g++)                # torch.compile needs a C++ compiler at runtime, even for a GPU-only run
if [ ${#pkgs[@]} -gt 0 ]; then
  # archive.ubuntu.com comes at 0.13 MB/s through the pod's proxy, the Tsinghua mirror at 11 MB/s
  # (2026-12-07). The mirror's list is handed to these two calls only; /etc/apt/sources.list stays as it is.
  opts=()
  if [ -n "${UBUNTU_MIRROR:-}" ]; then
    sed -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu#${UBUNTU_MIRROR%/}#g" /etc/apt/sources.list > /tmp/penelopeia-ubuntu.list
    opts+=(-o "Dir::Etc::sourcelist=/tmp/penelopeia-ubuntu.list" -o Dir::Etc::sourceparts=- -o APT::Get::List-Cleanup=0)
  fi
  apt-get ${opts[@]+"${opts[@]}"} update -q
  DEBIAN_FRONTEND=noninteractive apt-get ${opts[@]+"${opts[@]}"} install -y --no-install-recommends "${pkgs[@]}"
fi

echo "== engine at $ENGINE, commit $COMMIT =="
# What is there is recorded as a tag: the tree usually arrives file by file and has no history. The
# engine's warm worker only needs HEAD, a clean tree and `git ls-files` to agree with each other.
have_commit() { [ -d "$ENGINE/.git" ] && git -C "$ENGINE" rev-parse -q --verify "refs/tags/upstream/$COMMIT" >/dev/null; }
if ! have_commit; then
  if [ -d "$ENGINE/.git" ] && git -C "$ENGINE" remote get-url origin >/dev/null 2>&1; then
    git -C "$ENGINE" fetch -q --depth 1 origin "$COMMIT" && git -C "$ENGINE" checkout -q "$COMMIT"
  else
    if [ -f "$FETCH" ]; then
      python3 "$FETCH" tree --out "$ENGINE" --commit "$COMMIT"
    elif ! timeout -k 10 120 git clone --depth 1 https://github.com/kaarelkaarelson/lingbot-world-v2-realtime "$ENGINE"; then
      # Without fetch_engine.py: git on this image talks to GitHub through GnuTLS, and that handshake
      # failed through the pod's proxy on 2026-12-07. curl (OpenSSL) works, so fall back to the tarball
      # of the exact commit, beside the proxy first (6 MB/s that day; 0.8 MB before it stalled when
      # proxied). -k: on a second try the clone moved at a few KB/s and was still alive two minutes
      # after timeout had sent it TERM. --speed-limit: for a tarball that stalls.
      echo "git clone failed; fetching commit $COMMIT as a tarball instead"
      rm -rf "$ENGINE"
      mkdir -p "$ENGINE"
      tarball="https://codeload.github.com/kaarelkaarelson/lingbot-world-v2-realtime/tar.gz/$COMMIT"
      { curl -sSL --noproxy "*" --retry 3 --speed-limit 10240 --speed-time 60 --max-time 900 "$tarball" \
        || curl -sSL --retry 3 --speed-limit 10240 --speed-time 60 --max-time 900 "$tarball"; } \
        | tar -xz -C "$ENGINE" --strip-components=1
    fi
    git -C "$ENGINE" init -q
    git -C "$ENGINE" add -A
    git -C "$ENGINE" -c user.name=setup_pod -c user.email=setup@localhost commit -qm "snapshot of $COMMIT"
  fi
  git -C "$ENGINE" tag "upstream/$COMMIT"
fi

# The two prebuilt kernels that setup.sh would otherwise curl from the GitHub release, at about
# 200 KB/s from the pod. It skips the ones in wheels/. fetch_engine.py checks them against the
# sha256 in the GitHub API; if that does not work out, setup.sh downloads them itself.
if [ -f "$FETCH" ]; then
  python3 "$FETCH" wheels --out "$ENGINE/wheels" || echo "wheels not prefetched; setup.sh downloads them from GitHub"
fi

# From the pod, PyPI downloads move at about 0.3 MB/s and this mirror at 5.7 MB/s (the same wheels).
# The image's pip already points there, in /root/.config/pip/pip.conf. uv, which setup.sh uses when
# there is no Python 3.12, does not read that file. PYPI_INDEX= leaves uv on PyPI.
PYPI_INDEX=${PYPI_INDEX-https://pypi.tuna.tsinghua.edu.cn/simple}
if [ -n "$PYPI_INDEX" ] && [ ! -e "$HOME/.config/uv/uv.toml" ]; then
  mkdir -p "$HOME/.config/uv"
  printf '[[index]]\nurl = "%s"\ndefault = true\n' "$PYPI_INDEX" > "$HOME/.config/uv/uv.toml"
fi

cd "$ENGINE"

# setup.sh is another bash: the functions come along exported, and so must the variables they read.
export HERE ENGINE WHEELS WHEELS_MIRROR
export -f hf one_at_a_time uv from_wheelhouse   # inherited by setup.sh, a child bash; the real `hf` CLI takes over once setup is done
# A try is cut off at UV_HTTP_TIMEOUT seconds without data as well; 30 s, uv's default, was too short for
# a wheel from the proxied route (nvidia-cusparselt on 2026-12-07). 300 s is pip's own default.
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} PIP_DEFAULT_TIMEOUT=${PIP_DEFAULT_TIMEOUT:-300}
# setup.sh installs uv itself, with `command -v uv || curl …`, but the exported function above
# shadows the name, so on a fresh image that check finds the function and the binary never lands;
# every uv() call then runs `timeout ''` and dies with 127 (new pod on 2026-12-30). Install the
# binary here when there is none, with the same installer setup.sh would run.
if ! type -ap uv >/dev/null; then
  echo "== installing uv (setup.sh's check finds our function, not the binary) =="
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  export PATH="$HOME/.local/bin:$PATH"
fi

HF_TOKEN=${HF_TOKEN:-from-modelscope} ./setup.sh

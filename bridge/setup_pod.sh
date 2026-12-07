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
#   scp bridge/setup_pod.sh bridge/fetch_engine.py bridge/record_chunks.py penelopeia-pod:~/
# On the pod, in two tmux panes (or as two jobs of bridge/pod_job.sh from the Mac):
#   bash ~/setup_pod.sh --weights 2>&1 | tee ~/g1/weights.log   # the 18.7 GB; about 40 min at 8 MB/s
#   bash ~/setup_pod.sh             2>&1 | tee ~/g1/setup.log    # the rest; waits for the weights
# The second can start at once: its weight download waits for the first, then finds every file there.
#
# Both can be rerun after an interruption: files that are complete are kept.
#
# Check the download path without a GPU or the engine:
#   bash bridge/setup_pod.sh --selftest
#
# Not yet run through to the end on a GPU (written 2026-12-07 from the pod's measured state and
# the engine's setup.sh). The --selftest path was run on the Mac.
set -euo pipefail

ENGINE=${ENGINE:-$HOME/lingbot-world-v2-realtime}
# The commit bridge/record_chunks.py and the local source snapshot were written against.
COMMIT=${COMMIT:-89e8b7f66aa835100aac2a7c96d1397021accd22}
HERE=$(cd "$(dirname "$0")" && pwd)
FETCH="$HERE/fetch_engine.py"

# Run a command under an exclusive lock, when the system has flock.
one_at_a_time() {
  local lock=$1
  shift
  if command -v flock >/dev/null; then flock "$lock" "$@"; else "$@"; fi
}

# Everything setup.sh installs, it installs with `uv`, so it gets this function instead of the binary.
#   - The PyTorch hosts are reached beside the proxy. The PyTorch index points the nvidia-* wheels
#     (most of its 3.5 GB) at pypi.nvidia.com, which answers a 301 to pypi.nvidia.cn, so both have to
#     be on the list: with only the .com there, uv followed the redirect through the proxy and the
#     same five wheels sat for minutes in every try. From this pod, measured on 2026-12-07:
#     pypi.nvidia.cn 0.8 MB/s through the proxy, 11.2 MB/s beside it; the torch wheel 8.4 and 9.9.
#   - A try that has not ended after UV_TRY_S seconds is killed and starts over, up to 4 tries: the
#     cache keeps every wheel that finished, so each try gets further than the last.
uv() {
  local real try=0 code bypass="pypi.nvidia.com,.nvidia.com,pypi.nvidia.cn,.nvidia.cn,download.pytorch.org"
  real=$(type -ap uv | head -n 1) || { echo "setup_pod.sh: uv is not on PATH" >&2; return 127; }
  export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$bypass" no_proxy="${no_proxy:+$no_proxy,}$bypass"
  while true; do
    if timeout -k 15 "${UV_TRY_S:-1200}" "$real" "$@"; then
      return 0
    else
      code=$?
    fi
    try=$((try + 1))
    if [ "$try" -ge 4 ]; then
      echo "setup_pod.sh: uv $1 $2 failed after $try tries, last exit code $code" >&2
      return "$code"
    fi
    echo "setup_pod.sh: uv $1 $2 ended with $code on try $try; trying again, finished wheels are cached" >&2
    sleep 5
  done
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
if [ ${#pkgs[@]} -gt 0 ]; then
  apt-cache show "${pkgs[@]}" >/dev/null 2>&1 || apt-get update -q
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${pkgs[@]}"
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
      # of the exact commit. -k: on a second try the clone moved at a few KB/s and was still alive two
      # minutes after timeout had sent it TERM. --speed-limit: on 2026-12-07 that tarball stalled.
      echo "git clone failed; fetching commit $COMMIT as a tarball instead"
      rm -rf "$ENGINE"
      mkdir -p "$ENGINE"
      curl -sSL --retry 3 --speed-limit 10240 --speed-time 60 --max-time 900 \
        "https://codeload.github.com/kaarelkaarelson/lingbot-world-v2-realtime/tar.gz/$COMMIT" \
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

export -f hf one_at_a_time uv   # inherited by setup.sh, a child bash; the real `hf` CLI takes over once setup is done
# A try is cut off at UV_HTTP_TIMEOUT seconds without data as well; 30 s, uv's default, was too short for
# a wheel from the proxied route (nvidia-cusparselt on 2026-12-07). 300 s is pip's own default.
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} PIP_DEFAULT_TIMEOUT=${PIP_DEFAULT_TIMEOUT:-300}
HF_TOKEN=${HF_TOKEN:-from-modelscope} ./setup.sh

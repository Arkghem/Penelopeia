#!/usr/bin/env bash
# Pod setup for this project: the engine's own setup.sh, with the weights fetched from ModelScope.
#
# Why: from the pod, Hugging Face downloads run at about 0.17 MB/s, which is about 30 hours for the
# 18.7 GB of weights. ModelScope serves the same files at about 8 MB/s. On 2026-12-07 the sha256 of
# every large file was compared between the two sites and they match, and the small config files
# were compared byte for byte.
#
# How: `hf download` is replaced by a shell function for the duration of setup.sh. Everything else
# in setup.sh (Python 3.12 via uv, PyTorch 2.8 cu128, the prebuilt sm_120 kernels, the warm-up)
# runs unmodified.
#
#   scp bridge/setup_pod.sh penelopeia-pod:~/          (from the repository root, on the Mac)
#   ssh -t penelopeia-pod                              (then, inside tmux)
#   bash ~/setup_pod.sh 2>&1 | tee ~/g1/setup.log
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
  python3 - "$repo" "$dir" "${files[@]}" <<'PY'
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


print(f"== weights of {repo} from ModelScope -> {out} ==")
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

command -v git >/dev/null || { echo "setup_pod.sh: git is missing (apt-get install -y git)"; exit 1; }

echo "== engine at $ENGINE, commit $COMMIT =="
# Shallow: GitHub serves this pod at about 0.25 MB/s, and the default branch already has about 75 MB
# of images and example data. The engine's warm worker only needs HEAD and the working tree.
#
# git on this image talks to GitHub through GnuTLS, and that handshake failed through the pod's proxy
# on 2026-12-07. curl (OpenSSL) works, so a failed clone falls back to the tarball of the exact commit,
# turned into a local git repository: the warm worker's code hash only needs a tree and a diff.
# -k 10: on the second try the handshake went through but at a few KB/s, and git clone was still alive
# two minutes after timeout had sent it TERM (its remote-https helper was gone and it sat in state R),
# so the fallback would never have started. KILL follows TERM by 10 s.
if [ ! -d "$ENGINE/.git" ]; then
  if ! timeout -k 10 120 git clone --depth 1 https://github.com/kaarelkaarelson/lingbot-world-v2-realtime "$ENGINE"; then
    echo "git clone failed; fetching commit $COMMIT as a tarball instead"
    rm -rf "$ENGINE"
    mkdir -p "$ENGINE"
    curl -sSL "https://codeload.github.com/kaarelkaarelson/lingbot-world-v2-realtime/tar.gz/$COMMIT" \
      | tar -xz -C "$ENGINE" --strip-components=1
    git -C "$ENGINE" init -q
    git -C "$ENGINE" add -A
    git -C "$ENGINE" -c user.name=setup_pod -c user.email=setup@localhost commit -qm "snapshot of $COMMIT"
  fi
fi
if [ "$(git -C "$ENGINE" rev-parse HEAD)" != "$COMMIT" ]; then
  git -C "$ENGINE" fetch -q --depth 1 origin "$COMMIT" && git -C "$ENGINE" checkout -q "$COMMIT"
fi
cd "$ENGINE"

export -f hf   # inherited by setup.sh, a child bash; the real `hf` CLI takes over once setup is done
HF_TOKEN=${HF_TOKEN:-from-modelscope} ./setup.sh

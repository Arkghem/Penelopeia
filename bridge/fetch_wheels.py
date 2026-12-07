#!/usr/bin/env python3
"""Download the wheels named in a uv lock file with curl, one connection per file, checked by sha256.

Why: the engine's setup.sh installs PyTorch with `uv pip install ... --index-url download.pytorch.org`.
From the pod, uv kept its downloads on one long-lived connection, and that connection kept slowing
down: on 2026-12-07 the same five nvidia wheels sat at a few hundred KB/s, or at nothing, through
five tries, while a new connection to the same file moved at 11 MB/s. So the files are fetched
here first, one resumable curl per file, each checked against the sha256 that uv's own resolution
wrote into the lock, and uv then installs from the directory with --no-index.

  uv pip compile req.txt --index-url https://download.pytorch.org/whl/cu128 --python .venv/bin/python \
      --format pylock.toml --no-header --no-annotate -o pylock.toml
  python3 fetch_wheels.py --lock pylock.toml --out ~/g1/wheelhouse
  uv pip install --no-index --find-links ~/g1/wheelhouse -r req.txt

Files that are already there with the right hash are left alone, so this can be rerun after an
interruption. The hosts in DIRECT are fetched without the proxy, because from the pod they are
many times faster that way; the rest go through the proxy like any other command there.
Standard library only.
"""
import argparse
import concurrent.futures
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse

DIRECT = ("pypi.nvidia.com", ".nvidia.com", "pypi.nvidia.cn", ".nvidia.cn", ".pytorch.org")
WORKERS = 4
MIN_BPS = 20_000      # a transfer slower than this for a minute is cut off and resumed


def read_lock(path):
    """(name, url, sha256) for every wheel in a pylock.toml written by `uv pip compile`."""
    text = open(path, encoding="utf-8").read()
    wheels = []
    for block in text.split("[[packages]]")[1:]:
        name = re.search(r'^name = "([^"]+)"', block, re.M)
        line = re.search(r"^wheels = \[(.*)\]$", block, re.M)
        if not name or not line:
            sys.exit(f"{path}: a package without wheels: {block[:80]!r}")
        for url, sha in re.findall(
                r'\{ url = "([^"]+)"[^{}]*?hashes = \{ sha256 = "([0-9a-f]{64})" \} \}', line.group(1)):
            wheels.append((name.group(1), url, sha))
    if not wheels:
        sys.exit(f"{path}: no wheels found; write it with `uv pip compile --format pylock.toml`")
    return wheels


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source(url, mirrors):
    """The URL to fetch: the same file from the first mirror whose prefix fits."""
    for old, new in mirrors:
        if url.startswith(old):
            return new + url[len(old):]
    return url


def file_name(url):
    # A wheel's URL escapes "+" as %2B; the file on disk has to carry the real name or uv will
    # not recognise it as a wheel.
    return urllib.parse.unquote(os.path.basename(urllib.parse.urlsplit(url).path))


def without_proxy(host, direct):
    return any(host == d or (d.startswith(".") and host.endswith(d)) for d in direct)


def fetch(wheel, out, direct, mirrors, lock):
    """One (name, url, sha256): leaves the file in out when its hash matches."""
    name, url, want = wheel
    url = source(url, mirrors)
    base = file_name(url)
    dest = os.path.join(out, base)
    if os.path.exists(dest) and sha256(dest) == want:
        return f"have  {base}"
    part = dest + ".part"
    t0 = time.monotonic()
    cmd = ["curl", "-sS", "-L", "--retry", "5", "--retry-delay", "2", "--continue-at", "-",
           "--speed-limit", str(MIN_BPS), "--speed-time", "60", "-o", part, url]
    if without_proxy(urllib.parse.urlsplit(url).hostname, direct):
        cmd[1:1] = ["--noproxy", "*"]
    for attempt in range(1, 10):
        with lock:
            print(f"  fetch {base} (try {attempt})", flush=True)
        subprocess.run(cmd, check=False)   # resumes what the last try left in the .part
        if os.path.exists(part) and sha256(part) == want:
            size = os.path.getsize(part)
            os.replace(part, dest)
            with lock:
                print(f"        {size / 1e6:.0f} MB in {time.monotonic() - t0:.0f} s", flush=True)
            return f"fetched {base}"
        if attempt % 3 == 0 and os.path.exists(part):
            os.remove(part)   # three tries without the right bytes: a fresh start instead of a resume
    if os.path.exists(part):
        os.remove(part)
    raise RuntimeError(f"{base}: not delivered with sha256 {want[:12]}")


def main():
    p = argparse.ArgumentParser(description="Fetch the wheels of a uv lock file with curl, checked by sha256.")
    p.add_argument("--lock", required=True, help="pylock.toml from `uv pip compile --format pylock.toml`")
    p.add_argument("--out", required=True, help="directory the wheels go to")
    p.add_argument("--direct", action="append", default=[],
                   help="fetch this host (or .suffix) without the proxy; repeatable")
    p.add_argument("--mirror", action="append", default=[], metavar="PREFIX=PREFIX",
                   help="replace the start of a wheel's URL, to fetch the same file from a mirror")
    a = p.parse_args()
    direct = DIRECT + tuple(a.direct)
    mirrors = [tuple(m.split("=", 1)) for m in a.mirror]
    wheels = read_lock(a.lock)
    os.makedirs(a.out, exist_ok=True)
    print(f"== {len(wheels)} wheels from {a.lock} -> {a.out} ==", flush=True)
    lock = threading.Lock()
    failed = []
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(fetch, w, a.out, direct, mirrors, lock) for w in wheels]
        for fut in concurrent.futures.as_completed(futures):
            try:
                with lock:
                    print(f"  {fut.result()}", flush=True)
            except Exception as e:  # reported at the end; the other files still get their turn
                failed.append(str(e))
                with lock:
                    print(f"  FAILED  {e}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} of {len(wheels)} wheels did not arrive; rerun to retry just these")
    total = sum(os.path.getsize(os.path.join(a.out, file_name(source(u, mirrors)))) for _, u, _ in wheels)
    print(f"== {total / 1e9:.2f} GB in {a.out} ==", flush=True)


if __name__ == "__main__":
    main()

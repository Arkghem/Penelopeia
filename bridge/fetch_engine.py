#!/usr/bin/env python3
"""Fetch the engine's files from GitHub one by one, checking every file against the GitHub API.

Why not git clone: measured from the pod on 2026-12-07 through its proxy, a clone fails the TLS
handshake or moves at a few KB/s, the tarball of the commit broke at 0.8 MB of 88 MB, a raw file
came at 12 KB/s and a release asset at 200 KB/s. The same raw file through a GitHub mirror came at
0.75 MB/s. A mirror is run by who knows, so nothing it serves is kept unchecked: `tree` compares
each file with its git blob hash and `wheels` with the release asset's sha256, both read from
api.github.com directly. GitHub itself is among the sources too, for a network where it is fastest.

  python3 fetch_engine.py tree   --out ~/lingbot-world-v2-realtime [--commit SHA] [--workers 6]
  python3 fetch_engine.py tree   --repo ocornut/imgui --commit v1.93.1 --under imgui.h ... --out DIR
  python3 fetch_engine.py wheels --out ~/lingbot-world-v2-realtime/wheels [--tag v0.1.0]

`tree` writes every file of the commit except the bulk under docs/, experiments/ and assets/ (the
paper, GIFs and recorded results, 71 MB; nothing in lingbot/ or tests/ reads them). examples/ and
tests/golden/ are included: importing lingbot.cli opens examples/03/prompt.txt, and `lingbot bench`
runs examples/03. `wheels` writes the two prebuilt kernels of the release into the directory where
the engine's setup.sh looks first, so it does not download them itself.

`tree` takes any public repository: `--repo` is owner/name (the default is the engine's) and
`--commit` a commit or a tag. The renderer's Dear ImGui sources in third_party/imgui/ were fetched
this way, restricted with several `--under` to the files it compiles.

Files that are already there and match are left alone, so both commands can be rerun after an
interruption. Standard library only: runs on the pod's Python 3.10 and honours https_proxy.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

OWNER, REPO = "kaarelkaarelson", "lingbot-world-v2-realtime"
ENGINE_REPO = f"{OWNER}/{REPO}"
LEFT_OUT = ("docs/", "experiments/", "assets/")
# URL templates for one file ({path}), in the order they are tried until speeds have been measured.
# The first two are GitHub mirrors that take the whole GitHub URL after their prefix.
MIRRORS = ("https://gh-proxy.com/", "https://ghfast.top/")
UA = {"User-Agent": "penelopeia-fetch_engine"}
GRACE_S = 30            # a source may be slow this long before its speed is judged
BIG = 512 * 1024        # above this a file goes to the fastest source measured, without trying the rest


def api(path, repo=ENGINE_REPO):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}" + path,
                                 headers={**UA, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def host(url):
    return urllib.parse.urlsplit(url).hostname


def url_of(template, path):
    return template.format(path=urllib.parse.quote(path))


def blob_sha(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_sha(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(url, size, min_bps, sink=None):
    """Streams url into sink(block), or returns the body. A socket timeout alone lets a source that
    trickles hold a file for hours, so the speed is judged too: after the grace period the running
    average has to stay above half of min_bps, and size at min_bps is the hard deadline."""
    t0 = time.monotonic()
    deadline = t0 + GRACE_S + size / min_bps
    blocks = [] if sink is None else None
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        done = 0
        while True:
            b = r.read(1 << 16)
            if not b:
                break
            done += len(b)
            if sink is None:
                blocks.append(b)
            else:
                sink(b)
            now = time.monotonic()
            if now > deadline or (now > t0 + GRACE_S and done / (now - t0) < min_bps / 2):
                raise TimeoutError(f"slower than {min_bps / 1000:.0f} KB/s")
    return b"".join(blocks) if sink is None else None


class Sources:
    """The URL templates a file can come from, ordered by the speed each has shown on any file."""

    def __init__(self, templates):
        self.templates = templates
        self.bps = {}   # template -> bytes per second, 0 after a failure
        self.lock = threading.Lock()

    def record(self, template, bps):
        with self.lock:
            self.bps[template] = bps

    def order(self, big=False):
        with self.lock:
            known = sorted((t for t in self.templates if t in self.bps), key=lambda t: -self.bps[t])
            unknown = [t for t in self.templates if t not in self.bps]
        # Every source gets a small file before the ranking decides; a big file has no time for that.
        return known + unknown if big and known else unknown + known


def fetch_blob(item, dest, sources):
    """Writes one file of the tree from the first source whose bytes match the API's blob hash."""
    path, sha, size, mode = item
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        with open(dest, "rb") as f:
            if blob_sha(f.read()) == sha:
                return "have"
    problems = []
    for template in sources.order(big=size > BIG):
        url = url_of(template, path)
        t0 = time.monotonic()
        try:
            data = read(url, size, min_bps=20_000)
            got = blob_sha(data)
            if len(data) != size or got != sha:
                raise ValueError(f"{len(data)} B, blob {got[:10]}; expected {size} B, blob {sha[:10]}")
        except Exception as e:  # any failure only means the next source gets this file
            sources.record(template, 0)
            problems.append(f"{host(url)}: {type(e).__name__} {e}")
            continue
        elapsed = time.monotonic() - t0
        sources.record(template, size / elapsed)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        with open(dest + ".part", "wb") as f:
            f.write(data)
        os.chmod(dest + ".part", 0o755 if mode == "100755" else 0o644)
        os.replace(dest + ".part", dest)
        return f"{size / 1e3:.0f} KB from {host(url)} in {elapsed:.1f} s"
    raise RuntimeError(f"{path}: " + " | ".join(problems))


def fetch_asset(asset, dest, want_sha, urls):
    """Streams one release asset to dest from the first source whose bytes match the API's sha256."""
    part = dest + ".part"
    for url in urls:
        t0 = time.monotonic()
        h, done, mark = hashlib.sha256(), [0], [0.1]
        try:
            with open(part, "wb") as f:
                def write(b):
                    f.write(b)
                    h.update(b)
                    done[0] += len(b)
                    if done[0] >= mark[0] * asset["size"]:
                        print(f"    {100 * done[0] / asset['size']:3.0f} %  {done[0] / 1e6:.0f} MB, "
                              f"{done[0] / (time.monotonic() - t0) / 1e6:.2f} MB/s", flush=True)
                        mark[0] += 0.1

                read(url, asset["size"], min_bps=100_000, sink=write)
            if done[0] != asset["size"] or h.hexdigest() != want_sha:
                raise ValueError(f"{done[0]} B, sha256 {h.hexdigest()[:10]}; expected {asset['size']} B, "
                                 f"sha256 {want_sha[:10]}")
        except Exception as e:  # any failure only means the next source gets this file
            print(f"    {host(url)}: {type(e).__name__} {e}; next source", flush=True)
            continue
        elapsed = time.monotonic() - t0
        os.replace(part, dest)
        return f"{asset['size'] / 1e6:.0f} MB from {host(url)} in {elapsed:.0f} s, " \
               f"{asset['size'] / elapsed / 1e6:.2f} MB/s"
    if os.path.exists(part):
        os.remove(part)
    raise RuntimeError(f"{asset['name']}: no source delivered the file the API describes")


def cmd_tree(a):
    tree = api(f"/git/trees/{a.commit}?recursive=1", a.repo)
    if tree.get("truncated"):
        sys.exit("the tree listing is truncated; fetch the commit with git instead")
    items = []
    for it in tree["tree"]:
        if it["type"] != "blob" or (a.under and not it["path"].startswith(tuple(a.under))):
            continue
        if not a.under and it["path"].startswith(LEFT_OUT):
            continue
        if it["mode"] not in ("100644", "100755"):
            sys.exit(f"{it['path']}: mode {it['mode']} is not a plain file")
        items.append((it["path"], it["sha"], it["size"], it["mode"]))
    items.sort(key=lambda i: i[2])  # the small ones first, so the sources are ranked before the big ones
    print(f"== {len(items)} files, {sum(i[2] for i in items) / 1e6:.2f} MB, commit {a.commit[:12]}"
          + ("" if a.under else f"; {', '.join(LEFT_OUT)} left out") + " ==", flush=True)
    owner, _, name = a.repo.partition("/")
    raw = f"https://raw.githubusercontent.com/{owner}/{name}"
    sources = Sources([m + raw + f"/{a.commit}/{{path}}" for m in MIRRORS] + [
        raw + f"/{a.commit}/{{path}}", f"https://cdn.jsdelivr.net/gh/{owner}/{name}@{a.commit}/{{path}}"])
    failed = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(fetch_blob, i, os.path.join(a.out, i[0]), sources): i[0] for i in items}
        for fut in concurrent.futures.as_completed(futures):
            try:
                print(f"  {fut.result():>40}  {futures[fut]}", flush=True)
            except Exception as e:
                failed.append(futures[fut])
                print(f"  {'FAILED':>40}  {e}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} of {len(items)} files did not arrive; rerun to retry just these")


def cmd_wheels(a):
    assets = [x for x in api(f"/releases/tags/{a.tag}")["assets"] if x["name"].endswith(".whl")]
    if not assets:
        sys.exit(f"release {a.tag} has no wheels")
    os.makedirs(a.out, exist_ok=True)
    for x in assets:
        algo, _, digest = (x.get("digest") or "").partition(":")
        dest = os.path.join(a.out, x["name"])
        if algo != "sha256":
            # Upstream's setup.sh takes this file from GitHub without a check; leave that to it.
            print(f"  no sha256 in the API for {x['name']}; setup.sh downloads it")
            continue
        if os.path.exists(dest) and os.path.getsize(dest) == x["size"] and file_sha(dest, "sha256") == digest:
            print(f"  have  {x['name']} ({x['size'] / 1e6:.1f} MB)")
            continue
        print(f"  fetch {x['name']} ({x['size'] / 1e6:.1f} MB), sha256 {digest[:12]}", flush=True)
        urls = [m + x["browser_download_url"] for m in MIRRORS] + [x["browser_download_url"]]
        print(f"  {fetch_asset(x, dest, digest, urls)}  {x['name']}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Fetch the engine's files, checked against the GitHub API.")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tree", help="the files of one commit")
    t.add_argument("--out", required=True, help="the engine directory")
    t.add_argument("--repo", default=ENGINE_REPO, help="owner/name of a public repository")
    t.add_argument("--commit", default="89e8b7f66aa835100aac2a7c96d1397021accd22",
                   help="a commit or a tag")
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--under", action="append", help="only this directory or file (repeatable)")
    w = sub.add_parser("wheels", help="the prebuilt kernels of one release")
    w.add_argument("--out", required=True, help="the engine's wheels directory")
    w.add_argument("--tag", default="v0.1.0")
    a = p.parse_args()
    try:
        {"tree": cmd_tree, "wheels": cmd_wheels}[a.cmd](a)
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        sys.exit(f"the GitHub API is not usable from here: {e}")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Apply this project's patches to a checkout of kaarelkaarelson/lingbot-world-v2-realtime at commit 89e8b7f.
#
#   bash bridge/apply_engine_patch.sh                        # third_party/lingbot-world-v2-realtime, the Mac's snapshot
#   bash bridge/apply_engine_patch.sh ~/lingbot-world-v2-realtime
#   bash bridge/apply_engine_patch.sh <dir> --check          # only say what state the files are in
#
# This is the one place the project changes the engine's source (docs/游戏提案.md, "一局一轮"; the rule
# "hooks only" and its exception are in AGENTS.md). The engine is not in git: bridge/fetch_engine.py fetches
# it file by file and checks each against the GitHub API's blob hash, so the next fetch undoes a patch.
# Run this again after one, and after a fresh install.
#
# Each file is matched by its sha1: untouched (the engine at 89e8b7f) gets the patch, already patched is left
# alone, so this is safe to repeat. A file in any other state stops the script: an engine at another commit,
# or someone's local edit.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
target=${1:-"$here/../third_party/lingbot-world-v2-realtime"}
check=false
for arg in "$@"; do
  [ "$arg" = "--check" ] && check=true
done
[ "$target" = "--check" ] && target="$here/../third_party/lingbot-world-v2-realtime"

sha1() {
  if command -v sha1sum >/dev/null 2>&1; then sha1sum "$1" | cut -d' ' -f1; else shasum -a 1 "$1" | cut -d' ' -f1; fi
}

# file, sha1 at 89e8b7f, sha1 with the patch, patch
patched() {
  local file=$1 before=$2 after=$3 patch=$4 path="$target/$1" now
  if [ ! -f "$path" ]; then
    echo "no such file: $path" >&2
    exit 1
  fi
  now=$(sha1 "$path")
  if [ "$now" = "$after" ]; then
    echo "already patched  $file  ($patch)"
    return
  fi
  if [ "$now" != "$before" ]; then
    echo "unexpected $file: sha1 $now is neither the engine at 89e8b7f ($before) nor the patched file ($after); not touching it" >&2
    exit 1
  fi
  if $check; then
    echo "not patched      $file  ($patch)"
    return
  fi
  patch -p1 -s -N -d "$target" < "$here/engine_patches/$patch"
  if [ "$(sha1 "$path")" != "$after" ]; then
    echo "$file: patched, but its sha1 is not $after" >&2
    exit 1
  fi
  echo "patched          $file  ($patch)"
}

echo "engine: $target"
patched lingbot/pipelines/lingbot_world.py \
  4cc4c8cc306b74123a61743ec0cf94a45d27b9f8 fbc68a25a3b5cbb5a05e8cd6be6960aef2e2a731 rollout_stream.patch

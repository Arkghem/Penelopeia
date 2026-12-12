#!/usr/bin/env bash
# Run a long command on the pod detached from the SSH session, and watch it from the Mac.
#
#   bridge/pod_job.sh start setup 'time bash ~/setup_pod.sh'   # returns at once
#   bridge/pod_job.sh watch setup                              # until the job ends or stalls; Ctrl-C stops watching
#   bridge/pod_job.sh log setup                                # last 40 lines
#   bridge/pod_job.sh list                                     # the jobs on the pod and their state
#
# Each job has ~/g1/<name>.cmd, .start, .log and .done on the pod: the command, when it started, its
# output, and its exit code once it has ended. The pod keeps running a job after the SSH session that
# started it goes away. A job that needs the engine's virtual environment starts with
# `. ~/lingbot-world-v2-realtime/.venv/bin/activate &&`.
#
# "watch" prints the pod's download rate next to the log size, because installers are quiet while they
# download. It exits with code 3 when neither has moved for STALL_MIN minutes (default 12, long enough
# for a compile), so that someone looks at the job instead of waiting forever.
set -euo pipefail

POD=${POD:-penelopeia-pod}
# A pod that has no entry in ~/.ssh/config: POD=root@host POD_PORT=28374 (the daily 4-GPU pod since 2026-12-12).
POD_PORT=${POD_PORT:-}
DIR=${DIR:-/root/g1}
STALL_MIN=${STALL_MIN:-12}
INTERVAL=${INTERVAL:-30}

# One TCP connection, reused: the daily pod's gateway closes new connections when they come too fast
# (2026-12-12: three within a minute got "Connection closed" for some minutes after). The socket lives
# in /tmp and is hashed per pod; it goes away CONTROL_PERSIST seconds after the last use.
CONTROL_PERSIST=${CONTROL_PERSIST:-900}
ssh_pod() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=auto -o "ControlPersist=$CONTROL_PERSIST" \
    -o "ControlPath=/tmp/ssh-penelopeia-%C" ${POD_PORT:+-p "$POD_PORT"} "$POD" "$@"; }
usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

case "${1:-}" in
  start)
    [ $# -ge 3 ] || usage
    name=$2
    shift 2
    cmd64=$(printf '[ -f "%s/env.sh" ] && . "%s/env.sh"\n%s\n' "$DIR" "$DIR" "$*" | base64 | tr -d '\n')
    ssh_pod "mkdir -p '$DIR' && printf '%s' '$cmd64' | base64 -d > '$DIR/$name.cmd' \
      && date -u +%FT%TZ > '$DIR/$name.start' && rm -f '$DIR/$name.done' \
      && (setsid nohup bash -c 'bash \"\$1\"; echo \$? > \"\${1%.cmd}.done\"' _ '$DIR/$name.cmd' \
            > '$DIR/$name.log' 2>&1 < /dev/null &) \
      && sleep 1 && echo \"started $name at \$(cat '$DIR/$name.start')\""
    ;;
  watch)
    [ $# -eq 2 ] || usage
    name=$2
    idle=0
    last_rx=""
    last_size=""
    begin=$SECONDS
    echo "watching job $name on $POD (log: $DIR/$name.log); a stall is $STALL_MIN min without downloads or output"
    while true; do
      sleep "$INTERVAL"
      state=$(ssh_pod "d='$DIR/$name'; \
        printf 'RX=%s SIZE=%s GPU=%s' \"\$(awk '/:/ {s+=\$2} END {printf \"%.0f\", s}' /proc/net/dev)\" \
          \"\$(stat -c %s \$d.log 2>/dev/null || echo 0)\" \
          \"\$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | paste -sd/ -)\"; \
        [ -f \$d.done ] && printf ' DONE=%s' \"\$(cat \$d.done)\"; echo; \
        grep -v '^$' \$d.log 2>/dev/null | tail -n 3 | cut -c1-120") || { echo "ssh to the pod failed; retrying"; continue; }
      rx="" size="" gpu="" code=""
      for kv in $(printf '%s\n' "$state" | sed -n 1p); do
        case "$kv" in RX=*) rx=${kv#RX=};; SIZE=*) size=${kv#SIZE=};; GPU=*) gpu=${kv#GPU=};; DONE=*) code=${kv#DONE=};; esac
      done
      [ -n "$rx" ] || { echo "could not read the pod's state; retrying"; continue; }
      rate=0
      [ -n "$last_rx" ] && rate=$(( (rx - last_rx) / INTERVAL ))
      # gpu is "used,util/used,util/..." with one pair per card
      gpu_fmt=$(printf '%s' "$gpu" | awk -F'[/,]' '{for (i = 1; i < NF; i += 2) printf "%s%s MiB %s %%", (i > 1 ? ", " : ""), $i, $(i + 1)}')
      printf '[%4d min] download %6d KB/s | log %5d KB | gpu %s | %s\n' \
        "$(( (SECONDS - begin) / 60 ))" "$((rate / 1024))" "$((size / 1024))" "$gpu_fmt" \
        "$(printf '%s\n' "$state" | sed -n 2p | cut -c1-70)"
      if [ "$rate" -lt 102400 ] && [ "$size" = "$last_size" ]; then idle=$((idle + INTERVAL)); else idle=0; fi
      if [ -n "$code" ]; then
        echo "job $name ended with exit code $code after $(( (SECONDS - begin) / 60 )) min of watching"
        ssh_pod "tail -n 60 '$DIR/$name.log'"
        exit "$code"
      fi
      if [ "$idle" -ge $((STALL_MIN * 60)) ]; then
        echo "STALL: no downloads and no output for $STALL_MIN min"
        ssh_pod "tail -n 40 '$DIR/$name.log'"
        exit 3
      fi
      last_rx=$rx
      last_size=$size
    done
    ;;
  log)
    [ $# -eq 2 ] || usage
    ssh_pod "tail -n ${LINES:-40} '$DIR/$2.log'"
    ;;
  list)
    ssh_pod "cd '$DIR' 2>/dev/null || exit 0; for f in *.start; do [ -f \"\$f\" ] || continue; n=\${f%.start}; \
      printf '%-16s %s  %s  %s KB logged\n' \"\$n\" \"\$(cat \$f)\" \"\$([ -f \$n.done ] && echo \"exit=\$(cat \$n.done)\" || echo running)\" \
        \"\$((\$(stat -c %s \$n.log 2>/dev/null || echo 0) / 1024))\"; done"
    ;;
  *)
    usage
    ;;
esac

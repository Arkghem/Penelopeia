[ -f "/root/g2/env.sh" ] && . "/root/g2/env.sh"
. ~/lingbot-world-v2-realtime/.venv/bin/activate && cd ~/Penelopeia && python bridge/bridge.py --dry --dry-chunk-seconds 0.2 --seconds 3 --out /tmp/dry

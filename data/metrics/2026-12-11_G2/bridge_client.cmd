[ -f "/root/g2/env.sh" ] && . "/root/g2/env.sh"
. ~/lingbot-world-v2-realtime/.venv/bin/activate && cd ~/Penelopeia && python bridge/bridge.py --port 9000 --keys client --out ~/g2/bridge_client --seconds 3600

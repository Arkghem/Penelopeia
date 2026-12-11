[ -f "/root/g2/env.sh" ] && . "/root/g2/env.sh"
. ~/lingbot-world-v2-realtime/.venv/bin/activate && cd ~/Penelopeia && python bridge/bridge.py --port 9000 --keys script --out ~/g2/bridge --seconds 3600

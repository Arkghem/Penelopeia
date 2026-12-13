[ -f "/root/g3/env.sh" ] && . "/root/g3/env.sh"
export LINGBOT_ROLLOUT_STREAM=1; . ~/lingbot-world-v2-realtime/.venv/bin/activate && cd ~/Penelopeia && echo "LINGBOT_ROLLOUT_STREAM=$LINGBOT_ROLLOUT_STREAM" && python bridge/bridge.py --port 9000 --scene wall --frame_num 4093 --keys client --out ~/g3/bridge --seconds 7200

[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && . ~/lingbot-world-v2-realtime/.venv/bin/activate && CUDA_VISIBLE_DEVICES=1 python train/smoke_cam.py --entry patch --data $HOME/d1/recordings/wall_forward_s102 --out $HOME/d1/eval/d1d_smoke_patch.json

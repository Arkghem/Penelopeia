[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=3 FRAMES=1 bash train/g3_runs.sh

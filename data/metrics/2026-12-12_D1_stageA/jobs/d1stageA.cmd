[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && LR=1e-3 DROP=0.9 bash train/stage_a.sh

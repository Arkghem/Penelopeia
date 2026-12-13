[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && EVAL=$HOME/d1/eval/pilot4b ONLY="4:1" GPUS=2 bash train/g2_pilot.sh

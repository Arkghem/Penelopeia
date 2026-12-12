[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && ONLY="2:1 3:1" GPUS=3 bash train/g2_pilot.sh

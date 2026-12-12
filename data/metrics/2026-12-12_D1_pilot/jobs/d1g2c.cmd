[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && ONLY="4:1 1:1" GPUS=3 bash train/g2_pilot.sh

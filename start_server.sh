#!/bin/sh
# ViMax Studio on the GPU server: http://100.116.96.30:4200 (Tailscale only).
# It runs as the system service vimax-studio and starts by itself after a reboot.
# Run this only to restart it by hand (for example after copying new code).
systemctl restart vimax-studio && echo "studio restarted (status: systemctl status vimax-studio, log: /root/vimax/studio/studio.log)"

# Signs the studio on the GPU server in to Claude (its own login, separate from anyone else on the server).
ssh -t -i "$env:USERPROFILE\.ssh\gpu_key" -p 24197 root@121.158.120.139 "CLAUDE_CONFIG_DIR=/root/vimax/claude-home /root/vimax/claude/node_modules/.bin/claude auth login"

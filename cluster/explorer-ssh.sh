#!/usr/bin/env bash
# Usage: ./explorer-ssh.sh [remote command...]   (no args = interactive shell)
# Key-only since RC dropped passwords on 2026-11-06; host, user and key come from `Host explorer` in ~/.ssh/config.
# BatchMode: fail fast instead of hanging on a prompt; accept-new: trust a new login node once, refuse a changed key.
exec ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 explorer "$@"

#!/bin/bash
# ABOUTME: Pod-side launcher: runs a harness script detached from the ssh channel, logging to /workspace/out/<name>.log.
# ABOUTME: Usage: bash /workspace/steering/bg.sh <name> <script.py> [args...]; ends the log with EXIT <code>.
name=$1; shift
cd /workspace && source steering/env.sh
setsid nohup bash -c "$PY steering/$* ; echo EXIT \$?" > /workspace/out/$name.log 2>&1 < /dev/null &
disown
echo "started $name"

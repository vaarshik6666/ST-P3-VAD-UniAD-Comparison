#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
PIN="$(cat "$SCRIPT_DIR/stp3_commit.txt")"
cd "$PROJ"
[ -d ST-P3 ] || git clone https://github.com/OpenDriveLab/ST-P3.git
cd ST-P3
if [ "$(git rev-parse HEAD)" != "$PIN" ]; then
  git checkout --detach "$PIN"
fi
git rev-parse HEAD | tee "$PROJ/stp3_commit.txt"

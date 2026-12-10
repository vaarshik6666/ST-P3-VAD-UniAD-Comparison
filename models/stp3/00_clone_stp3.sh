#!/bin/bash
source "$(dirname "$0")/common.sh"
cd "$PROJ"
[ -d ST-P3 ] || git clone https://github.com/OpenDriveLab/ST-P3.git
cd ST-P3 && git rev-parse HEAD | tee "$PROJ/stp3_commit.txt"

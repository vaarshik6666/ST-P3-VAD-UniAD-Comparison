#!/bin/bash
set -e
source "$(dirname "$0")/common.sh"
module load python3.10-anaconda/2023.03
source activate "$ENV"
pip install -q gdown
gdown 1fPAzrgohTVeFfyXSUh5wUHB_US8v9HFa -O "$CKPT"
ls -lh "$CKPT"

#!/bin/bash
set -e
source "$(dirname "$0")/common.sh"
module load python3.10-anaconda/2023.03
if [ ! -d "$ENV/conda-meta" ]; then
conda create -y -p "$ENV" python=3.7.10 pip -c conda-forge --override-channels
fi
source activate "$ENV"
pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r "$(dirname "$0")/stp3_requirements.txt"
cd "$PROJ/ST-P3"
python -c "import torch, torchvision, pytorch_lightning, efficientnet_pytorch, timm, fvcore, nuscenes, cv2, skimage; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"
python -c "import stp3.metrics, stp3.models.encoder, stp3.config; print('stp3 imports OK')"

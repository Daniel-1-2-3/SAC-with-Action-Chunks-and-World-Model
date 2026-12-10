#!/bin/bash
set -e
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_capability())"
apt-get update
# libgl1-mesa-glx no longer exists on newer Ubuntu (it would abort this
# script under set -e); libgl1 + libglx-mesa0 are its replacements.
apt-get install -y libegl1 libgl1 libglu1-mesa libosmesa6 libosmesa6-dev libglx-mesa0
# bash install.sh

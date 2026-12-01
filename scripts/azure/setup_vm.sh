#!/usr/bin/env bash
# Pregateste un VM Ubuntu (Azure) pentru extragerea de trasaturi. Se ruleaza o singura data:
#   bash setup_vm.sh
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/zippox-png/Sistem-detectie-somnolenta.git}"
REPO_DIR="$HOME/Sistem-detectie-somnolenta"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

sudo apt-get update
# libgl1 / libglib2.0-0: necesare pentru OpenCV si MediaPipe pe un server fara ecran
sudo apt-get install -y git unzip tmux python3-venv python3-pip libgl1 libglib2.0-0

if [ ! -d "$REPO_DIR" ]; then
    git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
# aceleasi versiuni ca pe laptop, ca landmark-urile sa fie identice;
# headless = OpenCV fara interfata grafica (nu e nevoie de ferestre pe server)
.venv/bin/pip install mediapipe==1.1.1 opencv-python-headless==5.0.0.93 \
    numpy==2.5.4 pandas==3.1.0 pyarrow==26.0.1 gdown pytest

mkdir -p models
if [ ! -f models/face_landmarker.task ]; then
    wget -q -O models/face_landmarker.task "$MODEL_URL"
fi

.venv/bin/python -m pytest -q
echo
echo "Gata. Porneste procesarea intr-o sesiune tmux:"
echo "  tmux new -s rldd"
echo "  bash scripts/azure/process_rldd.sh"

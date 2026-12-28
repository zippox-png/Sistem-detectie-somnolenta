#!/usr/bin/env bash
# Descarca si proceseaza UTA-RLDD arhiva cu arhiva, ca sa nu fie nevoie de ~230 GB de disc:
#   descarcare .zip -> dezarhivare -> extragere cadre -> stergere video -> urmatoarea arhiva
# La final construieste data/features.parquet din toate cadrele.
#
#   bash scripts/azure/process_rldd.sh             # toate cele 10 arhive
#   ONLY=Fold1_part1 bash scripts/azure/process_rldd.sh   # una singura (proba)
#
# Se poate intrerupe si reporni: arhivele terminate sunt marcate in $WORK/done/,
# iar clipurile deja procesate dintr-o arhiva neterminata se sar.
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=.venv/bin/python
WORK="${WORK:-$HOME/rldd}"          # descarcari + videoclipuri temporare
OUT="${OUT:-data}"                  # data/frames/*.parquet si data/features.parquet
WORKERS="${WORKERS:-$(nproc)}"
FPS="${FPS:-15}"

# id-urile Google Drive ale arhivelor din folderul "Drowsiness"
FOLDS=(
    "Fold1_part1 16x8afSOwfbdGAjUbfRFvwGj1ie8Lf5Do"
    "Fold1_part2 1qPoJ06jeznytP_BGJ25hxdQy7eYTTjyk"
    "Fold2_part1 12uVMVLv_kRXzQb4QDdru9RK3G9hzfpPQ"
    "Fold2_part2 1nYGUpqE3x5ZeRLgDeMlUN4K_ccPjM2pe"
    "Fold3_part1 1-JhE5TfkNyr4UbQk6PSkkpI7z-SChkWS"
    "Fold3_part2 1LZU5KfJkFMj2pIkGwb3RjHDazoUfxSYQ"
    "Fold4_part1 1IYKdrjvawf90bG_cfeoWA4rZSymllFbD"
    "Fold4_part2 1zJlASBwABBgVSULQLiia0R_Eqar8_B3D"
    "Fold5_part1 16w30wEgcAbaUr4gx9o4sl_2TbIunD5yA"
    "Fold5_part2 1loOQE1-hoNM5dIOjXHI2Ss5NjjoPZcX6"
)

mkdir -p "$WORK/done" "$WORK/videos" "$OUT"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

for entry in "${FOLDS[@]}"; do
    read -r name id <<< "$entry"
    if [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ]; then
        continue
    fi
    if [ -f "$WORK/done/$name" ]; then
        log "$name: deja procesat"
        continue
    fi

    zip="$WORK/$name.zip"
    videos="$WORK/videos/$name"

    if [ ! -d "$videos" ]; then
        log "$name: descarc"
        # descarcarea se reia de unde a ramas daca e intrerupta
        .venv/bin/gdown --continue "https://drive.google.com/uc?id=$id" -O "$zip"
        log "$name: dezarhivez ($(du -h "$zip" | cut -f1))"
        rm -rf "$videos.tmp"   # ramas de la o dezarhivare intrerupta
        unzip -q "$zip" -d "$videos.tmp"
        mv "$videos.tmp" "$videos"
        rm -f "$zip"
    fi

    log "$name: extrag trasaturi cu $WORKERS procese"
    "$PY" scripts/build_dataset.py "$videos" --out "$OUT" --fps "$FPS" \
        --workers "$WORKERS" --extract-only

    rm -rf "$videos"
    touch "$WORK/done/$name"
    log "$name: gata, disc liber: $(df -h "$WORK" | awk 'NR==2 {print $4}')"
done

log "Construiesc ferestrele"
"$PY" scripts/build_dataset.py --skip-extract --out "$OUT"
log "Terminat. Copiaza pe laptop: $(pwd)/$OUT/features.parquet si $(pwd)/$OUT/frames/"

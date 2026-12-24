#!/usr/bin/env bash
# Download PCPNet and the Stanford scans, generate every input of the experiments in data/, and check the SHA-256 sums.
# Existing files are kept, so the script can be rerun after an interruption. No GPU is needed.
#   bash data_prep/prepare_data.sh            # PYTHON=<python with numpy and plyfile> selects another interpreter
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python3}"
DOWNLOADS=data/downloads
mkdir -p "$DOWNLOADS"

for url in \
  https://geometry.cs.ucl.ac.uk/projects/2018/pcpnet/pclouds.zip \
  https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz \
  https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz \
  https://graphics.stanford.edu/pub/3Dscanrep/happy/happy_recon.tar.gz \
  https://graphics.stanford.edu/pub/3Dscanrep/armadillo/Armadillo.ply.gz \
  https://graphics.stanford.edu/data/3Dscanrep/xyzrgb/xyzrgb_dragon.ply.gz \
  https://graphics.stanford.edu/data/3Dscanrep/xyzrgb/xyzrgb_statuette.ply.gz \
  https://graphics.stanford.edu/data/3Dscanrep/lucy.tar.gz; do
  file="$DOWNLOADS/$(basename "$url")"
  [[ -s "$file" ]] && continue
  echo "download $url"
  curl -fL --connect-timeout 30 --retry 3 -o "$file.part" "$url" || {
    echo "download failed: get $(basename "$url") from another source, put it in $DOWNLOADS/ and rerun this script" >&2
    exit 1
  }
  mv "$file.part" "$file"
done

"$PYTHON" data_prep/prepare_synthetic.py
"$PYTHON" data_prep/prepare_pcpnet.py
"$PYTHON" data_prep/prepare_stanford.py

echo "checking SHA-256 sums"
sha256sum --quiet -c data_prep/data.sha256 && echo "all inputs are identical to those of the experiments"

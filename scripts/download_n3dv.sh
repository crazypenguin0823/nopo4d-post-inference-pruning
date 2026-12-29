#!/usr/bin/env bash
set -euo pipefail
mkdir -p /mnt/e/VP/data/N3DV
cd /mnt/e/VP/data/N3DV

BASE="https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0"
for f in coffee_martini.zip cut_roasted_beef.zip flame_steak.zip; do
  echo "=== Downloading $f ==="
  curl -sSL -C - --retry 3 -o "$f" "$BASE/$f"
  stat -c "%n %s bytes" "$f"
done

sha256sum coffee_martini.zip cut_roasted_beef.zip flame_steak.zip > sha256sums.txt
cat sha256sums.txt
echo "=== Unzipping ==="
for f in coffee_martini.zip cut_roasted_beef.zip flame_steak.zip; do
  name="${f%.zip}"
  if [ ! -d "$name" ]; then
    python3 -m zipfile -e "$f" .
  fi
  echo "Extracted $name:"
  ls -la "$name" | head -n 10
done
echo "DONE!"

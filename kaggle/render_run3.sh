#!/bin/bash
# Render the Run 3 test takes from an already-trained Run 3 LoRA (the training notebook's saved output).
# Kaggle: GPU T4, Internet on, inputs = the training notebook's output (has out/patch/run3/final) + chiron-lora-data-v2.
export MPLBACKEND=Agg
OUT=/kaggle/working/out; mkdir -p $OUT
exec > >(tee -a $OUT/render.log) 2>&1
echo "== start $(date -u)"
FIN=$(find /kaggle/input -type d -name final -path '*run3*' | head -1)
[ -n "$FIN" ] || { echo "no run3/final under /kaggle/input"; find /kaggle/input -maxdepth 4; exit 1; }
echo "patch: $FIN"; ls -R "$FIN" | head -20
mkdir -p /root/pin/run3 && cp -r "$FIN" /root/pin/run3/final
DATA=$(dirname "$(find /kaggle/input -name key_bpm.csv | head -1)")
mkdir -p /root/w/sources && cp "$DATA/l6-snow-bed.wav" /root/w/sources/snowbed.wav
curl -sLo /root/serve_gpu.sh https://raw.githubusercontent.com/nessn1te/patchbay/album-beds/kaggle/serve_gpu.sh
# </dev/null: serve_gpu.sh's children must not eat the rest of this script when it is piped into bash.
INPUT_ROOT=/root/pin WORK=/root/w PATCHBAY_GIT_URL=https://github.com/nessn1te/patchbay PATCHBAY_GIT_REF=album-beds \
  PATCHBAY_JOB=beds PATCHBAY_ACESTEP_DTYPE=float32 PATCHBAY_SOURCE_DIR=/root/w/sources \
  BEDS_BATCH=/root/patchbay/kaggle/batches/run3-test-2026-12-16.json bash /root/serve_gpu.sh < /dev/null
cp -r /root/w/beds $OUT/beds; cp /root/w/takes/*.log $OUT/ 2>/dev/null
cd /kaggle/working && zip -qr chiron_run3_takes.zip out && ls -la chiron_run3_takes.zip out/beds/sketches
echo "== done $(date -u)"

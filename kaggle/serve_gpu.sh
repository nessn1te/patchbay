#!/bin/bash
# Run patchbay on a free Kaggle GPU with the real ACE-Step model and your patch.
#
# Kaggle notebook setup (GPU T4, Internet on):
#   Inputs: 1) this repo (as a private Kaggle dataset, or set PATCHBAY_GIT_URL)
#           2) one or more trained patches, each a folder with final/ (LoKr) or final/adapter/ (LoRA)
#   Cell:   !bash /kaggle/input/<repo-dataset>/kaggle/serve_gpu.sh
# Run it as "Save Version" so the takes in /kaggle/working/takes survive (draft sessions wipe after idle).
#
# What it does: installs ACE-Step + patchbay, starts the API with the GPU backend, then plays the demo:
# one bed per level through the patch, plus a base-vs-patch A/B, all through the same HTTP API.
set -euo pipefail
# Jupyter sets MPLBACKEND to its inline backend, which crashes ACE-Step's imports outside a notebook.
export MPLBACKEND=Agg
# Works on Colab too: set INPUT_ROOT (where the code + patch folders are) and WORK (where results go).
INPUT_ROOT=${INPUT_ROOT:-/kaggle/input}; WORK=${WORK:-/kaggle/working}
OUT=$WORK/takes; mkdir -p "$OUT"
exec > >(tee -a "$OUT/serve.log") 2>&1
echo "== start $(date -u)"
if ! nvidia-smi >/dev/null 2>&1; then
  echo "No GPU found. In the notebook's right panel set Accelerator to GPU T4, then run again."; exit 1
fi

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -d /root/ACE-Step-1.5 ] || git clone --depth 1 https://github.com/ACE-Step/ACE-Step-1.5.git /root/ACE-Step-1.5
cd /root/ACE-Step-1.5 && uv sync -q
mkdir -p /root/checkpoints && ln -sfn /root/checkpoints checkpoints
# PATCHBAY_ACESTEP_MODEL picks the model (default acestep-v15-base; acestep-v15-sft is the cleaner fine-tune).
uv run acestep-download --model acestep-v15-base --dir /root/checkpoints 2>&1 | tail -2
M=${PATCHBAY_ACESTEP_MODEL:-acestep-v15-base}
[ "$M" = acestep-v15-base ] || uv run acestep-download --model "$M" --dir /root/checkpoints 2>&1 | tail -2

# patchbay code
if [ -n "${PATCHBAY_GIT_URL:-}" ]; then
  git clone --depth 1 ${PATCHBAY_GIT_REF:+--branch "$PATCHBAY_GIT_REF"} "$PATCHBAY_GIT_URL" /root/patchbay
else
  PYPROJ=$(grep -rl --include=pyproject.toml 'name = "patchbay"' "$INPUT_ROOT" 2>/dev/null | head -1)
  [ -n "$PYPROJ" ] || { echo "patchbay code not found under $INPUT_ROOT"; exit 1; }
  cp -r "$(dirname "$PYPROJ")" /root/patchbay
fi
uv pip install -q --python /root/ACE-Step-1.5/.venv/bin/python "/root/patchbay[api,mcp]"

# Patches: every folder under /kaggle/input with a final/ (Side-Step output) is linked by its folder
# name (e.g. run1b, run2). "chiron" points at the newest kind: a PEFT LoRA (final/adapter) if there is one.
mkdir -p /root/patches/audio
FINALS=$(find "$INPUT_ROOT" -type d -name final -not -path '*/patchbay/*' | sort)
[ -n "$FINALS" ] || { echo "no patch folder with final/ under $INPUT_ROOT"; exit 1; }
for f in $FINALS; do ln -sfn "$(dirname "$f")" "/root/patches/audio/$(basename "$(dirname "$f")")"; done
if [ -z "${PATCH_SRC:-}" ]; then
  A=$(for f in $FINALS; do [ -d "$f/adapter" ] && echo "$f"; done | tail -1)
  PATCH_SRC=$(dirname "${A:-$(echo "$FINALS" | tail -1)}")
fi
ln -sfn "$PATCH_SRC" /root/patches/audio/chiron
echo "patches:"; ls -la /root/patches/audio; echo "chiron -> $PATCH_SRC"

# Album pieces for beds built from the songs (kaggle/prep_sources.py writes them here).
export PATCHBAY_SOURCE_DIR=${PATCHBAY_SOURCE_DIR:-$WORK/sources}; mkdir -p "$PATCHBAY_SOURCE_DIR"
echo "sources:"; ls "$PATCHBAY_SOURCE_DIR"
export PATCHBAY_BACKEND=acestep PATCHBAY_ACESTEP_ROOT=/root/ACE-Step-1.5 \
       PATCHBAY_PATCH_DIR=/root/patches PATCHBAY_OUTPUT_DIR=/root/outputs PATCHBAY_MAX_SECONDS=${PATCHBAY_MAX_SECONDS:-180}
nohup /root/ACE-Step-1.5/.venv/bin/patchbay-api --host 127.0.0.1 --port 8000 > "$OUT/api.log" 2>&1 &
echo "== waiting for the model to load $(date -u)"
for i in $(seq 1 90); do
  H=$(curl -sf localhost:8000/healthz || true)
  echo "$H" | grep -q '"warm":true' && break
  if echo "$H" | grep -q '"warm_error":"'; then echo "model failed to load: $H"; tail -60 "$OUT/api.log"; exit 1; fi
  if ! pgrep -f patchbay-api >/dev/null; then echo "API died:"; tail -40 "$OUT/api.log"; exit 1; fi
  sleep 10
done
curl -sf localhost:8000/healthz | grep -q '"warm":true' || { echo "model never loaded"; grep -v healthz "$OUT/api.log" | tail -60; exit 1; }

PY=/root/ACE-Step-1.5/.venv/bin/python
if [ "${PATCHBAY_JOB:-demo}" = beds ]; then
  # Full level beds: every scene, one seed, loop-ready. BEDS_SEED / BEDS_SECONDS / BEDS_XFADE / BEDS_LEVELS.
  BEDS_OUT=$WORK/beds $PY /root/patchbay/kaggle/render_beds.py
  # Batches can be loops, short sketches (loop: false) or both, so skip a folder that got nothing.
  shopt -s nullglob
  for f in $WORK/beds/loops/*.wav $WORK/beds/sketches/*.wav; do ffmpeg -v error -y -i "$f" -b:a 192k "${f%.wav}.mp3"; done
  shopt -u nullglob
else
  PATCHBAY_TAKES="$OUT" $PY /root/patchbay/kaggle/demo_client.py
  # Smaller copies to listen to and share
  for f in "$OUT"/*.wav; do ffmpeg -v error -y -i "$f" -b:a 192k "${f%.wav}.mp3"; done
fi
cp /root/outputs/jobs/*.json "$OUT/" 2>/dev/null || true
echo "== done $(date -u)"; ls -la "$OUT"

# Optional: share the API with the MCP server on your Mac for this session (free, no account):
#   wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cf && chmod +x cf
#   PATCHBAY_API_TOKEN=<pick one> (restart the API with it) ; ./cf tunnel --url http://localhost:8000
# then on the Mac: PATCHBAY_API_URL=https://<random>.trycloudflare.com PATCHBAY_API_TOKEN=<same> patchbay-mcp

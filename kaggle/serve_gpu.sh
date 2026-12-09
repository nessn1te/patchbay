#!/bin/bash
# Run patchbay on a free Kaggle GPU with the real ACE-Step model and your patch.
#
# Kaggle notebook setup (GPU T4, Internet on):
#   Inputs: 1) this repo (as a private Kaggle dataset, or set PATCHBAY_GIT_URL)
#           2) the trained patch: the "Save Version" output of the training notebook (has a final/ folder)
#   Cell:   !bash /kaggle/input/<repo-dataset>/kaggle/serve_gpu.sh
# Run it as "Save Version" so the takes in /kaggle/working/takes survive (draft sessions wipe after idle).
#
# What it does: installs ACE-Step + patchbay, starts the API with the GPU backend, then plays the demo:
# one bed per level through the patch, plus a base-vs-patch A/B, all through the same HTTP API.
set -euo pipefail
OUT=/kaggle/working/takes; mkdir -p "$OUT"
exec > >(tee -a "$OUT/serve.log") 2>&1
echo "== start $(date -u)"

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -d /root/ACE-Step-1.5 ] || git clone --depth 1 https://github.com/ACE-Step/ACE-Step-1.5.git /root/ACE-Step-1.5
cd /root/ACE-Step-1.5 && uv sync -q
mkdir -p /root/checkpoints && ln -sfn /root/checkpoints checkpoints
uv run acestep-download --model acestep-v15-base --dir /root/checkpoints 2>&1 | tail -2

# patchbay code
if [ -n "${PATCHBAY_GIT_URL:-}" ]; then
  git clone --depth 1 "$PATCHBAY_GIT_URL" /root/patchbay
else
  SRC=$(dirname "$(grep -l 'name = "patchbay"' /kaggle/input/*/pyproject.toml /kaggle/input/*/*/pyproject.toml 2>/dev/null | head -1)")
  cp -r "$SRC" /root/patchbay
fi
uv pip install -q "/root/patchbay[api,mcp]"

# The patch: first folder under /kaggle/input that has final/ (ACE-Step's saved adapter)
PATCH_SRC=${PATCH_SRC:-$(dirname "$(find /kaggle/input -type d -name final | head -1)")}
mkdir -p /root/patches/audio && ln -sfn "$PATCH_SRC" /root/patches/audio/chiron
echo "patch: $PATCH_SRC"; ls /root/patches/audio/chiron

export PATCHBAY_BACKEND=acestep PATCHBAY_ACESTEP_ROOT=/root/ACE-Step-1.5 \
       PATCHBAY_PATCH_DIR=/root/patches PATCHBAY_OUTPUT_DIR=/root/outputs
nohup uv run patchbay-api --host 127.0.0.1 --port 8000 > "$OUT/api.log" 2>&1 &
echo "== waiting for the model to load $(date -u)"
until curl -sf localhost:8000/healthz | grep -q '"warm":true'; do sleep 10; done

PATCHBAY_TAKES="$OUT" uv run python /root/patchbay/kaggle/demo_client.py
echo "== done $(date -u)"; ls -la "$OUT"

# Optional: share the API with the MCP server on your Mac for this session (free, no account):
#   wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cf && chmod +x cf
#   PATCHBAY_API_TOKEN=<pick one> (restart the API with it) ; ./cf tunnel --url http://localhost:8000
# then on the Mac: PATCHBAY_API_URL=https://<random>.trycloudflare.com PATCHBAY_API_TOKEN=<same> patchbay-mcp

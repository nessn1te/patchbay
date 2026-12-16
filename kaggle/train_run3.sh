#!/bin/bash
# Chiron LoRA Run 3: a LoRA trained ONLY on the 23 handmade level beds (no album songs), then a few test takes.
# Why: Runs 1b/2 learned from the album + beds and gave beds the album's texture but not its musical ideas.
# Kaggle: GPU T4 x2, Internet on, input = the chiron-lora-data(-v2) dataset. Run as "Save Version".
#   !curl -sL https://raw.githubusercontent.com/nessn1te/patchbay/album-beds/kaggle/train_run3.sh | bash
export MPLBACKEND=Agg
OUT=/kaggle/working/out; mkdir -p $OUT
exec > >(tee -a $OUT/pipeline.log) 2>&1
echo "== start $(date -u)"
EPOCHS=${RUN3_EPOCHS:-100}
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
cd /root && git clone --depth 1 https://github.com/ACE-Step/ACE-Step-1.5.git && cd /root/ACE-Step-1.5 || exit 1
uv sync -q || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p /root/checkpoints && ln -sfn /root/checkpoints checkpoints
uv run acestep-download --model acestep-v15-base --dir /root/checkpoints 2>&1 | tail -3
DATA=$(dirname "$(find /kaggle/input -name key_bpm.csv | head -1)")
echo "DATA=$DATA"
cat > /root/build_json.py <<'PY'
import csv, glob, json, os, sys
DATA = sys.argv[1] + "/"
# Ness's own words for each bed (what it's made from, what it does, the feel), Dec 16. They go into the
# caption before the tempo, so the LoRA learns what each word sounds like in these beds.
LABELS = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
bk = {r["File"]: r for r in csv.DictReader(open(DATA + "key_bpm.csv"))}
# Tempo + key per level, every song in its minor key (Ness, Dec 16): the old labels had D major for
# Martian Hands and no key for Haunting, Serial and Butterfly Moon.
LEVEL_KEY = {"1": (93, "E minor"), "2": (100, "G minor"), "3": (95, "A minor"), "4": (142, "E minor"),
             "5": (90, "D minor"), "6": (145, "A minor"), "7": (120, "E minor")}
def cap_end(name):
    bpm, key = LEVEL_KEY[name[1]]
    return f", {bpm} BPM, {key}"
samples = []
for wav in sorted(glob.glob(DATA + "l[1-7]-*-bed.wav")):  # the handmade beds only
    base = wav[:-4]; name = os.path.basename(wav)
    row = bk.get(name, {})
    cap = open(base + ".caption.txt").read().strip()
    if name[:-4] in LABELS:
        head, _, tail = cap.rpartition(", ")  # keep the tempo/key words at the end
        while tail.endswith("BPM") or tail.endswith("minor") or tail.endswith("major"):
            cap = head; head, _, tail = cap.rpartition(", ")
        cap = cap + ", " + LABELS[name[:-4]] + cap_end(name)
    print(name, "->", cap)
    samples.append({"audio_path": wav, "filename": name, "caption": cap,
        "lyrics": "[Instrumental]", "is_instrumental": True,
        "bpm": LEVEL_KEY[name[1]][0], "keyscale": LEVEL_KEY[name[1]][1], "timesignature": "4",
        "custom_tag": "ness nite", "labeled": True})
json.dump({"metadata": {"name": "chiron-beds", "custom_tag": "ness nite", "tag_position": "prepend",
           "num_samples": len(samples)}, "samples": samples}, open("/root/beds.json", "w"), indent=1)
print(len(samples), "beds")
PY
curl -sLo /root/run3_labels.json https://raw.githubusercontent.com/nessn1te/patchbay/album-beds/kaggle/run3_labels.json
uv run python /root/build_json.py "$DATA" /root/run3_labels.json || exit 1
echo "== preprocess $(date -u)"
uv run python train.py fixed --checkpoint-dir ./checkpoints --model-variant acestep-v15-base \
  --preprocess --audio-dir "$DATA/" --dataset-json /root/beds.json \
  --tensor-output ./tensors --dataset-dir ./tensors --output-dir ./run3 2>&1 | grep -v -i warning | tail -15
TRAIN="train.py fixed --checkpoint-dir ./checkpoints --model-variant acestep-v15-base --adapter-type lora --rank 64 --alpha 128 --dataset-dir ./tensors --output-dir ./run3 --epochs $EPOCHS --save-every 10 --offload-encoder"
echo "== train (2 GPUs, $EPOCHS epochs) $(date -u)"
yes | timeout 6h uv run python $TRAIN --num-devices 2 --strategy ddp 2>&1 | grep --line-buffered -i -E "checkpoint saved|complete|error|Traceback" | tail -40
if [ ! -d run3/final ]; then
  echo "== 2-GPU run failed, retrying on 1 GPU $(date -u)"
  rm -rf run3
  yes | uv run python $TRAIN 2>&1 | grep --line-buffered -i -E "checkpoint saved|complete|error|Traceback" | tail -40
fi
[ -d run3/final ] || { echo "== training failed"; exit 1; }
mkdir -p $OUT/patch/run3 && cp -r run3/final $OUT/patch/run3/final
grep -i "checkpoint saved" sidestep.log > $OUT/losses.txt; cat $OUT/losses.txt
echo "== test takes $(date -u)"
# Serve the new patch with patchbay and render the Run 3 test batch (also one variation built from the snow bed).
mkdir -p /root/run3work/sources && cp "$DATA/l6-snow-bed.wav" /root/run3work/sources/snowbed.wav
curl -sLo /root/serve_gpu.sh https://raw.githubusercontent.com/nessn1te/patchbay/album-beds/kaggle/serve_gpu.sh
INPUT_ROOT=$OUT/patch WORK=/root/run3work PATCHBAY_GIT_URL=https://github.com/nessn1te/patchbay PATCHBAY_GIT_REF=album-beds \
  PATCHBAY_JOB=beds PATCHBAY_ACESTEP_DTYPE=float32 PATCHBAY_SOURCE_DIR=/root/run3work/sources \
  BEDS_BATCH=/root/patchbay/kaggle/batches/run3-test-2026-12-16.json bash /root/serve_gpu.sh < /dev/null
cp -r /root/run3work/beds $OUT/beds; cp /root/run3work/takes/*.log $OUT/ 2>/dev/null
cd /kaggle/working && zip -qr chiron_run3.zip out -x 'out/patch/*' && ls -la chiron_run3.zip out/beds/sketches
echo "== done $(date -u)"

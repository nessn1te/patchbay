# patchbay

Serve custom LoRA "patches" to apps and AI agents, plus a batch media pipeline for preparing songs.

Built for **Killing Chiron**, a game by Unusual Assembly with music by Ness Nite. I am training a LoRA on my own
songs and hand-scored level beds, and patchbay is how the game's tools and AI agents play it: ask for
"a bed for level 3, rooftop" and get a WAV back.

> Built by Ness Nite directing AI coding agents (Claude). The design, the music and the patches are mine; the
> agents wrote most of the code under my direction.

## The idea, in studio terms

| Studio | patchbay |
|---|---|
| The synth | The base model (ACE-Step 1.5 for audio, SDXL for images) |
| A patch | A LoRA: a small file of trained settings that gives the synth my sound |
| The notes you play | The caption, e.g. `level 3 Tell Me, rooftop, 95 BPM, A minor` |
| Which take you keep | The seed: same seed + same patch = the same take, every time |
| Wet/dry knob | `strength`: 0 is the bare synth, 1 is the patch as trained |
| Re-amping a part from the record | `source`: build the bed from a piece of the album, so it keeps the song's chords and melody |
| The rack | The **API**: a server with a job queue, packaged in Docker |
| A MIDI controller for agents | The **MCP server**: tools like `make_bed(level=3)` |
| The edit + mastering chain | The **media pipeline**: FFmpeg trims, loudness, previews |

```mermaid
flowchart LR
  agent["AI agent<br/>(Claude, any MCP client)"] -- "make_bed(level=3)" --> mcp["MCP server<br/>patchbay-mcp"]
  tool["Game build tool /<br/>web UI / scripts"] -- "POST /v1/beds" --> api
  mcp -- HTTP --> api["API + job queue<br/>FastAPI, Docker"]
  api --> q[["queue<br/>(one GPU, one take at a time)"]]
  q --> b1["ACE-Step 1.5<br/>+ audio patch"]
  q --> b2["SDXL<br/>+ character patch"]
  q --> b3["mock synth<br/>(CPU, no weights)"]
  q --> b4["ComfyUI workflow<br/>(local or Comfy Cloud)"]
  b1 & b2 & b3 & b4 --> out[("WAV / PNG<br/>+ job records")]
  stems[("songs + lyrics")] --> media["patchbay-media<br/>FFmpeg pipeline"] --> train[("trimmed, loudness-matched<br/>training audio + previews")]
```

## Web UI

Open the API's address in a browser (e.g. `http://localhost:8000`) for a one-page front end with three tabs.

### Takes
Every scene's beds in one place: the hand-scored **Original** on top, then each generated take (seed,
strength, caption words) and your own paint-over, all on one shared playhead. The picked take is starred.
Flip between them mid-play with the Original / A / B switch or the number keys, so the comparison is always
in time. Press **☆ Make this my pick** (or `P`) to star your favorite; it's saved in the library's
`picks.json`, so rebuilding the library keeps it, and an "in game" badge still marks the take the game uses.
**Put in the game** (two clicks) writes that take over the scene's bed file in your game as Ogg Vorbis with
the same name, so every Audio Zones map that plays the bed hears it. The file it replaces is copied to your
backups folder first, and the Map tab plays whatever is in the game.
"Make more takes like this" opens Generate with the same scene, seed and strength filled in.

### Map
A read-only top-down view of each Audio Zones map from the game: every zone drawn to scale with its name, its
fade ring and the bed it plays (and which take). Click a zone to hear it alone, or drag the Chiron marker
around to hear the zones crossfade the way they do in the game. Editing stays in Godot; when a top-down
picture of the level exists it is drawn underneath, otherwise a 5 m grid.

Takes and Map read a **bed library**, a folder of MP3s, waveforms and zone maps built from your files:

```bash
patchbay-library demo ./library              # small demo made with the mock synth
patchbay-library build library.json ./library  # your own: scenes, originals, takes, picks, .tscn maps
PATCHBAY_LIBRARY=./library patchbay-api
```

The library is served read-only (`GET /v1/library`, `GET /v1/library/files/...`) and is never committed;
the build config points at your own audio and Godot project.

### Generate
1. **Pick a patch** (or "no patch" for the bare model): audio beds or character images.
2. **Describe the take**: tap a Killing Chiron level and scene, or write your own words. The box underneath
   shows the exact caption the model will read, with the trained trigger words highlighted.
3. **Generate**: set the seed (which take) and the strength slider (bare synth to full patch), then queue it.
   Each take shows its place in line, then renders.
4. **Compare**: **A / B** plays one seed through the bare model and the patch in sync, with a switch
   (or the `A`/`B` keys) to flip between them mid-play. Images get a drag-to-wipe compare.

It works the same against the mock backend, so it demos on a laptop with no GPU. It's a single static file
(`patchbay/web/index.html`, no build step) that only calls the public API.

## The pieces

### 1. API service (`patchbay-api`)
FastAPI app with an in-process job queue. Requests return `202` with a job id right away; one worker plays
jobs through the model in order, because a free T4 GPU has room for one model run at a time. Job records are
written to disk, so finished takes survive restarts.

| Endpoint | What it does |
|---|---|
| `POST /v1/beds` | Queue a bed: `{"level": 3, "scene": "rooftop", "duration": 30, "seed": 1234}` |
| `POST /v1/beds` + `"source"` | Build the bed from an album piece in `PATCHBAY_SOURCE_DIR` (ACE-Step cover mode). `cover_strength` 0-1 = how closely it follows the piece, `melody` 0-1 = hold the tune harder. `GET /v1/sources` lists the pieces |
| `POST /v1/beds/ab` | Queue the same caption and seed through the base model **and** the patch, to hear only what the patch changes |
| `POST /v1/images` | Queue a character image (SDXL or a ComfyUI workflow + LoRA) |
| `GET /v1/jobs/{id}` · `/output` · `DELETE` | Poll, download the WAV/PNG, cancel while queued |
| `PUT /v1/library/scenes/{id}/pick` | Star your favorite take for a scene |
| `POST /v1/library/scenes/{id}/send-to-game` | Write a take over the game's bed file (old one backed up first) |
| `GET /v1/library` | The bed library (scenes, originals, takes, picks, zone maps), if `PATCHBAY_LIBRARY` is set |
| `POST /v1/beds/preview` | Show the caption, tempo and key a bed request would use, without queueing it |
| `GET /v1/levels` · `/v1/patches` · `/healthz` | Level presets, loaded patches, model + queue status |
| `GET /` | The web UI |

#### Beds that sound like the album, not just its texture
A LoRA learns an album's *sound* (tone, space, mix). It doesn't learn the songs, so a words-only bed has the
album's colour but none of its chords or tunes. A source-built bed starts from the song: `kaggle/prep_sources.py`
splits a song with Demucs (or takes your own stems), drops drums (and optionally vocals), cuts the busiest
stretch to bed length, and the patch re-plays it. One-click Colab test: `kaggle/album_beds_colab.ipynb`.

Backends are chosen with `PATCHBAY_BACKEND`:
- `mock` (default): a small numpy synth that makes real, playable beds from the same inputs (tempo, key,
  seed, patch, strength). It lets anyone run the full stack on a laptop with no GPU and no weights.
- `acestep`: ACE-Step 1.5 on a CUDA GPU, loading an audio LoRA/LoKr patch.
- `sdxl`: SDXL with a character LoRA.
- `comfy`: runs a saved **ComfyUI** workflow (see below).

Combine them with `+`, e.g. `acestep+comfy`; for each output kind, the first backend listed that makes it wins.

#### ComfyUI backend: from "it works in Comfy" to a service
ComfyUI is where I explore a workflow by wiring nodes. Once one works, I save it in API format with
`{{slots}}` where the knobs go (`{{prompt}}`, `{{negative}}`, `{{seed}}`, `{{lora}}`, `{{strength}}`,
`{{width}}`, `{{height}}`, `{{steps}}`, `{{cfg}}`, `{{checkpoint}}`), and patchbay serves it through the same API,
queue, MCP tools and A/B page as everything else. `patchbay/workflows/image.json` is a plain SDXL + LoRA graph.

| Setting | What it does |
|---|---|
| `PATCHBAY_COMFY_URL` | ComfyUI server, default `http://127.0.0.1:8188`; `https://cloud.comfy.org` for Comfy Cloud |
| `PATCHBAY_COMFY_API_KEY` | Comfy Cloud key (sent as `X-API-Key`, never to the signed download URL) |
| `PATCHBAY_COMFY_WORKFLOWS` | Folder holding `image.json` (defaults to the bundled one) |
| `PATCHBAY_COMFY_CHECKPOINT` | Fills `{{checkpoint}}`, default `sd_xl_base_1.0.safetensors` |

Patches are the LoRAs ComfyUI already has (a patch name is the file name without its extension). "No patch"
runs the same graph with the LoRA at strength 0, so an A/B changes nothing but the patch.

Level presets (`patchbay/presets.py`) write captions in the exact wording the patch was trained on, because a
patch answers best to the words it learned.

### 2. MCP server (`patchbay-mcp`)
Wraps the API as agent tools: `list_levels`, `list_patches`, `make_bed`, `compare_patch`, `make_image`,
`job_status`, `cancel_job`. Tools wait for the queue, then save the file locally and return its path, so an
agent can hand a person the actual take. Errors come back as readable tool errors
("No audio patch 'x'. Available: ['chiron']").

Claude Desktop config (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "patchbay": {
      "command": "patchbay-mcp",
      "env": { "PATCHBAY_API_URL": "http://127.0.0.1:8000", "PATCHBAY_MCP_SAVE_DIR": "~/Music/patchbay-takes" }
    }
  }
}
```
Or run it over HTTP: `patchbay-mcp --http --port 8001` (endpoint `/mcp`).

### 3. Media pipeline (`patchbay-media`)
Batch prep for a folder of songs (`STEMS/<SONG>/mix.wav`, `song.json` with the BPM, `lyrics.txt` with
`[Verse]`/`[Chorus]` tags).

```bash
patchbay-media analyze STEMS                 # draft STEMS/<SONG>/sections.json
patchbay-media prep STEMS OUT --max-seconds 90   # trimmed WAVs, MP3 previews, report.md
```

- **Find the repeats.** Cuts the song into half-bar cells on the known tempo, describes each by harmony
  (chroma) and tone colour (24 bands), and builds a self-similarity matrix. Section edges are novelty peaks;
  a section is a repeat when it lines up along a diagonal with an earlier one. Output is a song form like
  `A B C B D E F B C B G`, and a plan that keeps the first pass of each section.
- **You stay in charge.** `sections.json` is a draft to check by ear. Edit `keep`/`start`/`end`, set
  `"source": "manual"`, and later runs won't overwrite it.
- **Splice.** One FFmpeg graph cuts the kept regions and joins them with short crossfades.
- **Loudness.** Two-pass EBU R128 `loudnorm` in linear mode (default -14 LUFS, -1 dBTP): one gain change, no
  squashing. If peaks would pass the ceiling, the song stays a little quieter rather than being limited.
- **Previews.** 30 s MP3 from the first time the most-repeated section plays (usually the hook), with fades.

First run on the 7-song Killing Chiron album (about 30 s on 4 CPU cores): 18.0 min in, 13.4 min out,
every song within about 2 LU of target and at or under -0.9 dBTP. Why: training on one pass of each section
instead of three choruses spends the GPU budget on new material.

### 4. Cloud storage for takes (optional, off by default)
Every finished take gets a small JSON **recipe** written next to it: model, patch name plus the exact
weights version (the training run the patch points at and a short sha256 of its weight files), strength,
requested seed and `seed_used`, caption, workflow, batch label, patchbay commit, time, and the original API
request. With a bucket configured, the take and its recipe are also uploaded to **Cloudflare R2** (or any
S3-compatible store) as each job finishes.

Keys are built from the recipe, so the bucket browses like a session folder:
```
patchbay/audio/chiron-run2/2026-12-15/l6-snow_s777_str80_<job>.wav
patchbay/audio/chiron-run2/2026-12-15/l6-snow_s777_str80_<job>.json
```

| Variable | What it is |
|---|---|
| `PATCHBAY_R2_BUCKET` | Bucket name. Nothing is uploaded unless this is set |
| `PATCHBAY_R2_ACCOUNT_ID` | Cloudflare account id (or `PATCHBAY_R2_ENDPOINT` for any S3 endpoint) |
| `PATCHBAY_R2_ACCESS_KEY_ID` · `PATCHBAY_R2_SECRET_ACCESS_KEY` | An R2 API token scoped to that one bucket |
| `PATCHBAY_R2_PREFIX` | Top folder in the bucket, default `patchbay` |
| `PATCHBAY_RUN_LABEL` | Optional text saved in every recipe, e.g. the batch file name |

```bash
pip install -e ".[api,storage]"
patchbay-store check                                   # settings ok? (never prints secrets)
patchbay-store upload beds/ --batch kaggle/batches/tune-2026-12-12.json   # a finished Colab batch, with beds.json
patchbay-store ls snow                                 # find takes
patchbay-store recipe <key>                            # how was this made?
patchbay-store again <key> --api http://127.0.0.1:8000 # same request, pinned to the seed actually used
```
- An upload failure never fails a render: the take stays on disk and the job's `meta.storage.error` says why.
- Keys go in environment variables only (Colab/Kaggle: the notebook's Secrets panel), never in the repo.
- Big files: `upload_file` switches to multipart uploads on its own for large takes and video.
- R2's free tier covers this use (10 GB stored a month, free egress).

## Run it

**Laptop, no GPU (mock backend):**
```bash
docker compose up --build             # API on :8000, MCP on :8001
curl -X POST localhost:8000/v1/beds -H 'content-type: application/json' \
     -d '{"level": 3, "scene": "rooftop", "duration": 30}'
python kaggle/demo_client.py          # one bed per level + an A/B, saved to ./patchbay-takes
```
Without Docker: `pip install -e ".[api,mcp,dev]"`, then `patchbay-api` and `patchbay-mcp`.
If Docker Hub rate-limits you: `docker build --build-arg BASE=mirror.gcr.io/library/python:3.12-slim .`

**Free GPU (Kaggle):** `kaggle/serve_gpu.sh` installs ACE-Step, mounts the trained patch, starts the API on the
GPU and runs the same demo client. Run it as "Save Version" so the takes persist. **NVIDIA box:**
`Dockerfile.gpu`.

**Media tools in Docker:** `STEMS_DIR=~/path/to/stems docker compose run --rm media prep /stems /out`

## Tests
`pytest` (33 tests): bed library and Godot map reading, API validation and errors, same-seed reproducibility, the patch changing the sound, A/B
seed sharing, queue limits and cancel, bearer-token auth, job records surviving a restart, an MCP client making
beds through a live server, and the media pipeline finding the repeats in a synthetic `A B A C A` song and
hitting its loudness target, the web UI page plus its caption preview, and the ComfyUI backend filling a saved workflow (patch and base)
against a stand-in ComfyUI server in both local and Comfy Cloud modes, and cloud storage (off by default,
recipe written locally, take + recipe uploaded to a mocked S3 bucket, upload failures not failing the take,
batch-folder upload and search).

## Privacy
LoRA weights, training data, songs and generated takes never go in this repo (`.gitignore` blocks
`patches/`, `stems/`, `outputs/`, audio and weight files). Patches are mounted read-only at run time.

## Status
- Mock backend, API, queue, MCP, Docker image and media pipeline: working and tested.
- ACE-Step backend: first real GPU run done on Kaggle (T4 x2, Dec 9, 2026) with the Run 1b LoKr patch.
  The demo client made one 30 s bed per level (L1-L7) plus a base-vs-patch A/B pair on the same seed.
  About 38 s of GPU time per 30 s bed after warmup.
- Known issue: on a T4 in fp16, some seeds give NaN/Inf latents (forcing float32 did not help). The backend
  now retries with the next seed (`PATCHBAY_NAN_RETRIES`, default 3) and records `seed_used` in the job.
  For an A/B, check that both jobs report the same `seed_used`.
- SDXL backend: written against the same calls as the Fyre training notebook; not yet run through the API.
- ComfyUI backend: tested against a stand-in server that speaks ComfyUI's API, not yet against a real
  ComfyUI or Comfy Cloud run. Comfy Cloud's docs cover `/api/prompt` and `/api/view`; reading results from
  `/api/history` is assumed to match local ComfyUI.
- Section finding is a heuristic draft (no ML). It is meant to be checked by ear.

# GoldClipper

GoldClipper turns long videos into short, vertical (1080x1920) clips with
word-by-word captions, ready for YouTube Shorts, Instagram Reels or TikTok.

The pipeline is a linear batch job:

1. Extract mono 16 kHz audio with ffmpeg.
2. Transcribe and word-align locally with WhisperX (audio never leaves the machine).
3. Split the transcript into overlapping chunks and ask an OpenAI-compatible model, through LangChain, for candidate clips (15-60 seconds, hook-first, self-contained, with exact first/last word anchors). Candidates are snapped to words, filtered (duration, weak openers, empty text), ranked globally 1-10, and only the best non-overlapping clips above the score threshold are kept.
4. Snap each clip to word boundaries, group the words into captions, and build an ASS subtitle file with an optional active-word highlight and entrance animation.
5. Track the largest face with OpenCV/MediaPipe and build a smoothed vertical crop path.
6. Render each clip in a single ffmpeg pass (crop, resize, burn captions, encode H.264/AAC).
7. Write `clips.csv` with the number, start, end and spoken text of every clip.

Everything runs inside Docker, so the host only needs Docker and an API key.

## Requirements

- Docker Desktop on Windows or macOS, or Docker Engine plus the Compose plugin on Linux.
- An OpenAI-compatible API endpoint, `OPENAI_API_KEY` and `OPENAI_MODEL`.
- A few GB of free disk space for the image, speech models and output.
- Optional: an NVIDIA GPU and the NVIDIA Container Toolkit for the GPU image.
- Optional: a LangSmith account if you want tracing.

## Quickstart

### 1. Install Docker Desktop

- **Windows:** install Docker Desktop from <https://docs.docker.com/desktop/setup/install/windows-install/>.
  Use the WSL2 backend (the default). In the Docker Desktop settings, enable
  *Use the WSL 2 based engine* and, under *Resources > WSL Integration*, enable
  your default distribution.
- **macOS:** install Docker Desktop from <https://docs.docker.com/desktop/setup/install/mac-install/>
  (Apple silicon or Intel build).
- **Linux:** install Docker Engine and the Compose plugin from
  <https://docs.docker.com/engine/install/> (or Docker Desktop for Linux).
  Add your user to the `docker` group, then log out and back in:
  `sudo usermod -aG docker "$USER"`.

Start Docker Desktop and wait until it reports that the engine is running.
`docker info` must succeed.

### 2. Put the project somewhere local

Clone or copy this folder to a local disk, for example `C:\GoldClipper`,
`~/GoldClipper` or `/opt/GoldClipper`.

> **Keep the repo out of OneDrive, iCloud Drive, Dropbox and similar synced
> folders.** The sync client locks files while ffmpeg writes them and slows
> down the multi-gigabyte model cache; on Windows it can also break Docker
> bind mounts.

### 3. Configure `.env`

Copy the example file and edit it:

```text
# Windows (PowerShell)
Copy-Item .env.example .env
notepad .env

# macOS / Linux
cp .env.example .env
$EDITOR .env
```

Set at least:

```dotenv
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

`OPENAI_MODEL` is the exact model name your endpoint accepts. Leave
`OPENAI_BASE_URL` empty for OpenAI, or set it when using a compatible gateway.
Never commit `.env`; it is ignored by Git.

### 4. Add videos

Put one or more videos in `input/`. Supported extensions are `.mp4`, `.mov`,
`.mkv`, `.webm` and `.avi` (case-insensitive). Alternatively, pass explicit
files or folders on the command line (see below).

### 5. Run

- **Windows:** double-click `start.bat`.
- **macOS:** double-click `start.command`. If macOS blocks it, right-click the
  file and choose *Open* once.
- **Linux:** make it executable once (`chmod +x start.sh`) and run `./start.sh`.

Each script changes to its own folder, checks that Docker is running and that
`.env` has a key, then runs:

```bash
docker compose up --build
```

You can run that command yourself from a terminal instead.

### 6. Collect the results

Results appear under `output/<video-name>/`:

```text
output/
  my-video/
    clip_001_12-18.5.mp4
    clip_002_42.25-55.mp4
    clips.csv
```

`clips.csv` uses UTF-8 with a BOM so Excel opens Hinglish text correctly.

## Configuration

Configuration lives in `caption_config.json` at the repo root. It is copied
into the Docker image when the image is built, so after editing it run the
start script again (it uses `--build`) or run
`docker compose up --build`. Do not edit `caption_config.json` inside the
container.

Every option can also be overridden for `clipper run` with a matching flag:
`--font-family Montserrat`, `--font-size 72`, `--no-bold`,
`--highlight-color "#00FF00"`, and so on. Boolean options get both `--name`
and `--no-name` forms.

### Caption options

| Option | Type | Allowed values | Default | Effect |
| --- | --- | --- | --- | --- |
| `font_family` | string | Any family from `clipper list-fonts` | `Arimo` | Caption font family. |
| `font_size` | integer | Positive integer | `64` | Font size at the 1080x1920 script resolution. |
| `bold` | boolean | `true`, `false` | `true` | Uses the bold face (ASS `Bold` = -1/0). |
| `text_color` | string | `#RRGGBB` | `#FFFFFF` | Inactive word colour. |
| `highlight_color` | string | `#RRGGBB` | `#FFD700` | Active word colour. |
| `outline_color` | string | `#RRGGBB` | `#000000` | Stroke colour. |
| `shadow_color` | string | `#RRGGBB` | `#000000` | Shadow colour. |
| `outline_width` | number | `>= 0` | `4` | Stroke thickness (ASS `Outline`). |
| `shadow_depth` | number | `>= 0` | `2` | Shadow distance (ASS `Shadow`). |
| `highlight_active_word` | boolean | `true`, `false` | `true` | Highlights the word being spoken (one Dialogue per word). |
| `uppercase` | boolean | `true`, `false` | `false` | Uppercases the caption text. |
| `position` | string | `bottom`, `center`, `top` | `bottom` | Vertical alignment. |
| `vertical_margin` | integer | `>= 0` | `500` | Margin from the top/bottom edge; ignored when centred. |
| `animation` | string | `none`, `fade`, `pop`, `scale`, `slide_up`, `bounce` | `bounce` | Entrance animation for each caption group. |
| `animation_duration_ms` | integer | `>= 0` | `300` | Animation length in milliseconds. |
| `animation_per_word` | boolean | `true`, `false` | `false` | `false` animates the group's first event only; `true` re-runs the animation on every word event (naive mode). |
| `grouping_mode` | string | `words`, `seconds` | `words` | How words are grouped into captions. |
| `words_per_group` | integer | `>= 1` | `3` | Group size in `words` mode. |
| `seconds_per_group` | number | `> 0` | `2.0` | Time window in `seconds` mode. |
| `break_on_sentence_end` | boolean | `true`, `false` | `true` | Ends a group after a word ending in `.`, `?` or `!`. |

### Pipeline options

| Option | Type | Allowed values | Default | Effect |
| --- | --- | --- | --- | --- |
| `chunk_minutes` | number | `> 0` | `2` | Candidate-selection transcript chunk window; adjacent windows overlap by up to 60 seconds so a clip is not cut by a boundary. |
| `whisper_model` | string | Any WhisperX model, e.g. `tiny`, `base`, `small`, `medium`, `large-v3` | `small` | Speech model; larger is slower and more accurate. |
| `language` | string | ISO language code, e.g. `en`, `hi`; empty/null auto-detects | `en` | Forces the transcription language. |
| `initial_prompt` | string | Any short text | Hinglish sample | Spelling/context hint passed to Whisper. |
| `compute_type` | string | `default`, `int8`, `int8_float16`, `float16`, `float32` | `int8` | WhisperX compute type; use `int8` on CPU. |
| `batch_size` | integer | Positive integer | `16` | WhisperX transcription batch size. |
| `crop_smoothing` | number | `0.0` to `1.0` | `0.5` | `0` follows the face directly; higher values glide more. |
| `encoder` | string | `libx264`, `nvenc` | `libx264` | Video encoder. `nvenc` is tested and falls back to `libx264` with a warning if unavailable. |

### Hinglish `initial_prompt`

Whisper often spells Hinglish words the English way or drops them entirely.
`initial_prompt` gives the model example vocabulary and spelling without
changing the audio. The shipped default is:

```text
Yeh video Hinglish mein hai, jismein Hindi aur English words mix hote hain.
```

Tune it for your channel: list names, brands, recurring Hindi words and the
spelling you want (for example `paise`, `paisa`, `bhai`, `yaar`). Keep it
short (one or two sentences); a long prompt biases the transcript too much.
The new prompt only takes effect when transcription is recomputed: run with
`--force` or delete the cached `transcript.json`. Clip selection stays cached
in `clips.json`.

### ASS stroke weight

ASS has no separate stroke-weight setting. The visible weight of a caption is
the combination of `outline_width` (the stroke size), `bold` (whether the bold
face is requested) and the font family itself. `outline_width` changes the
outline thickness; it does not make the letters heavier. If you need a heavier
look, choose a heavier/bolder family (for example `Bangers` or
`Barlow Condensed`) and/or increase `outline_width`.

### Animation behaviour

By default an animation runs once, on the first event of each caption group,
and the later per-word events of that group do not replay it. Set
`animation_per_word` to `true` for the naive behaviour where every word event
restarts the animation. The option only matters when
`highlight_active_word` is `true`; without word highlighting there is one event
per group anyway.

### End-of-clip highlight

Each active word is highlighted from its start until the next word starts. The
last word of the last group is held until the end of the clip, so the final
word does not vanish early when there is a little silence at the end.

## Command line

Inside Docker the `clipper` command is installed. `run` is the default command.

```bash
clipper run [INPUT_VIDEO ...] [--out DIR] [--config PATH] [--force]
clipper transcribe [INPUT_VIDEO ...] [--config PATH] [--force]
clipper select [INPUT_VIDEO ...] [--config PATH] [--force]
clipper render [INPUT_VIDEO ...] [--out DIR] [--config PATH] [--force]
clipper list-fonts
```

- With no `INPUT_VIDEO`, every supported file in `/data/input` (inside Docker)
  or `input/` (outside Docker) is processed.
- `transcribe` writes `audio.wav` and `transcript.json` to the workdir.
- `select` runs the LLM selection and word-boundary snapping. It reuses
  `transcript.json` and fails with a clear message if it is missing.
- `render` reuses `transcript.json` and `clips_snapped.json`, renders the
  clips and writes `clips.csv`.
- `--force` recomputes a stage even when its cached output exists.

Examples with the Compose service:

```bash
docker compose run --rm clipper clipper list-fonts
docker compose run --rm clipper clipper run
docker compose run --rm clipper clipper run --font-family Montserrat --font-size 72
docker compose run --rm clipper clipper render --force
```

## Caching and the work directory

Cached work lives in `.workdir/<video-id>/` (mounted at `/data/workdir` in
Docker). A stage is reused when its output file exists; the render stage also
requires a matching `render_key.txt` and every clip file. Deleting `.workdir/`
starts from scratch; deleting the output clips forces a re-render.

The render key covers all caption options, `crop_smoothing` and the encoder.
Editing only a caption option therefore re-renders the clips but reuses
transcription, clip selection and snapping. Transcription, chunking and
selection settings are not part of the render key.

`pipeline.log` in the workdir receives the traceback of any unexpected error;
the one-line CLI error points at that file. On a failed render the render-key
marker is not written, so the next run retries the render.

`llm_trace.md` in the workdir records the clip-selection stage while it runs:
the system prompt, then for every chunk the exact transcript text sent to the
model and the clips it answered with (or the error, if the call failed). The
file is rewritten from scratch each time selection actually runs, so it always
matches the current `clips.json`, and it is written chunk by chunk, so it can
be followed live while a video is being processed. The CLI prints its path
(`LLM trace: ...`) when selection starts.

## GPU (optional)

The default `Dockerfile` is CPU-only and works on any machine. The optional GPU
image is a Compose override:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Requirements:

1. An NVIDIA GPU with a recent driver (`nvidia-smi` works on the host).
2. The NVIDIA Container Toolkit installed and configured for Docker.
3. Docker Desktop users on Windows need WSL2 GPU support; native Linux is the
   best-supported path.

The GPU image uses `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04`. WhisperX
picks CUDA automatically when PyTorch sees it, so no extra flag is needed. Set
`"encoder": "nvenc"` if you also want NVIDIA video encoding; if the encoder is
missing or a test encode fails, GoldClipper prints a warning and falls back to
`libx264`.

The GPU path is optional and was not exercised on the development host (no
NVIDIA GPU or Docker there). The CPU image is the tested default.

## LangChain and LangSmith

The LLM layer is LangChain only:

- `langchain-core` and `langchain-openai` (plus `langsmith` as their dependency).
- `ChatOpenAI` for the chat model, a `ChatPromptTemplate` for the system prompt
  plus chunk text, and Pydantic models (`Clip`, `ClipList`) for structured
  output.
- LangChain retries are disabled on the client (`max_retries=0`) because
  `clipper.llm.call_llm` owns the retry policy: one initial attempt plus five
  retries with a 1/2/4/8/16 second backoff. Authentication and model-not-found
  errors are raised immediately instead of retried.
- A plain text `StrOutputParser` fallback is used when an endpoint does not
  support structured output; markdown fences are stripped before JSON parsing.
- No code imports or calls the `openai` SDK directly, and `openai` is present
  only as a transitive dependency of `langchain-openai`.
- LangGraph is intentionally not used: the pipeline is a linear batch job, so
  orchestration stays plain Python.

LangSmith tracing is optional and never required:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=ls-...
LANGSMITH_PROJECT=goldclipper
# LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

The legacy names `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`,
`LANGCHAIN_PROJECT` and `LANGCHAIN_ENDPOINT` still work as fallbacks. With
tracing on, each model call is tagged with the video id/name and chunk index,
so runs are searchable in LangSmith. Leave the variables empty to disable
tracing; the pipeline behaves exactly the same.

## Output layout

```text
input/                         your source videos
output/<video-name>/           rendered clips and clips.csv
.workdir/<video-id>/           audio.wav, transcript.json, clips.json,
                               clips_snapped.json, clips/, render_key.txt,
                               pipeline.log
```

`<video-id>` is the first 16 hex characters of a hash of the file name, size
and modification time. Renaming or changing a source file starts a new work
directory.

## Troubleshooting

### Docker is not running

`start.bat`, `start.command` and `start.sh` run `docker info` first. If it
fails, start Docker Desktop and wait until it says the engine is running, then
run the script again. On Linux, check `systemctl status docker` and your
membership in the `docker` group.

### WSL2 and virtualization

Docker Desktop on Windows needs WSL2 and hardware virtualization.

- Enable Intel VT-x or AMD-V in the BIOS/UEFI.
- Install or update WSL2: `wsl --install`, then `wsl --update`.
- Make sure *Virtual Machine Platform* and *Windows Subsystem for Linux* are
  enabled in *Turn Windows features on or off*.
- If Docker Desktop reports a WSL error, run `wsl --shutdown`, restart Docker
  Desktop, and check *Settings > Resources > WSL Integration*.

### OneDrive / synced folder problems

Symptoms include permission errors, files that never finish writing, very slow
builds, or Docker saying a bind mount is unavailable. Move the project to a
plain local folder outside OneDrive/iCloud/Dropbox (for example
`C:\GoldClipper`) and rerun.

### Disk space

The image, Whisper models, audio WAVs and rendered clips can use several GB.
GoldClipper prints `The disk is full. Free up space and try again.` when it
detects `ENOSPC`. Free space on the host and inside Docker:

```bash
docker system df
docker image prune
docker builder prune
```

Deleting `.workdir/` removes cached audio and transcripts. The model cache is
the `clipper-model-cache` volume; remove it only if you are happy to download
the models again.

### Invalid API key

An authentication failure is reported as
`OpenAI authentication failed. Check OPENAI_API_KEY in .env.` Check that the key
is current, has no stray quotes or spaces, and belongs to the endpoint in
`OPENAI_BASE_URL`. After editing `.env`, rerun the start script (or
`docker compose up --build`) so the container picks up the new values.

A wrong model name is reported as
`OpenAI model not found. Check OPENAI_MODEL in .env.`

### Unknown font

The error lists the valid families. Run `clipper list-fonts` to see the exact
names (`Arimo`, `Montserrat`, `Roboto`, `Open Sans`, `Figtree`,
`Barlow Condensed`, `Atkinson Hyperlegible`, `Bangers`, `Jost`). Family names
are case-sensitive. To add your own licensed font, put the `.ttf`/`.otf` file in
`src/clipper/fonts/`, rebuild the image and run `list-fonts` again. Arial,
Futura, Gibson, Komika Axis and Tiresias are proprietary and are replaced by
open OFL substitutes (see `src/clipper/fonts/README.md`).

### First run seems stuck

The first transcription downloads the Whisper model and can take several
minutes. It prints
`First run: downloading speech models, this can take several minutes.` Later
runs reuse the `clipper-model-cache` volume.

### No videos found

Only `.mp4`, `.mov`, `.mkv`, `.webm` and `.avi` files are picked up from the
input folder. Put the files directly in `input/` (subfolders are not scanned)
or pass explicit paths. The input folder is mounted at `/data/input` in
Docker.

### GPU not used / NVENC falls back

Check `nvidia-smi` on the host and that the container was started with the GPU
override. A `Warning: ... falling back to libx264.` line means `h264_nvenc` was
not listed or failed a one-frame test encode; rendering continues on the CPU.

### Permission problems on Linux

Rendered files are written as the container user (UID/GID 1000 by default). If
your user has a different id, set `UID` and `GID` in `.env` (or the shell
environment) before building:

```dotenv
UID=1001
GID=1001
```

Then rerun `docker compose up --build`.

## Project decisions

These are the ambiguity decisions recorded in `NOTES.md`:

- All bundled fonts are SIL Open Font License files. Arial, Futura, Gibson,
  Komika Axis and Tiresias cannot be redistributed, so Arimo, Jost, Figtree,
  Bangers and Atkinson Hyperlegible are bundled instead. The default
  `font_family` is `Arimo`.
- If a family has several files, the family map prefers the Regular face; the
  other faces stay in the folder for libass to use.
- A failed audio extraction deletes the partial `audio.wav` so a failed run
  cannot poison the cache.
- `find_videos` accepts a folder or one explicit file; only the top level of a
  folder is scanned, and an explicit unsupported file is reported by name.
- A clip whose transcript has no usable word timings passes through unsnapped
  instead of being dropped.
- Missing word timings are interpolated between neighbours; a leading gap
  starts at 0 and a trailing gap collapses to the previous word's end.
- Clip selection uses the absolute transcript timestamps. Clips are validated
  and clamped but never filtered by duration, count or overlap; overlapping
  clips across chunks are allowed and duplicates are expected.
- Snapping anchors a clip start to the start of the LLM's optional `first_word`
  phrase and a clip end to the end of its optional `last_word` phrase, choosing
  the occurrence nearest the reported timestamp. When an anchor is missing or
  unmatched it falls back to the nearest word start/end; exact ties go to the
  earlier boundary. Clips whose end would land before their start are dropped.
- The LLM call makes one initial attempt plus five retries (six attempts in
  total) with a 1/2/4/8/16 second backoff.
- Caption animation runs on a group's first event by default; set
  `animation_per_word` to replay it for every word. The final word highlight is
  held to the end of the clip.
- The crop uses the latest face sample at or before each frame, holds the last
  position over gaps, centres when no face is ever found, smooths with an EMA
  (`1 - crop_smoothing`), and caps panning at a constant 120 px/s (the config
  has no pan-speed key).
- Face tracks are cached per clip and reused only while the clip start/end
  still match. The render key covers caption options, `crop_smoothing` and the
  encoder, so caption-only edits rerender without retranscribing or reselecting.
- The LLM client is built lazily only when selection actually runs, so a fully
  cached run does not need `OPENAI_API_KEY`.
- Docker is not installed on the development host, so the Docker/GPU paths were
  validated structurally (Compose files parse, wheels include the fonts,
  start scripts handle their error paths) rather than by a real container run.

## Tests

With a local Python 3.11+ environment:

```bash
python -m pip install -e .
python -m pytest -q -m "not slow"
```

The `slow` marker covers an end-to-end A/V sync test that encodes media with
ffmpeg. Run `python -m pytest -q` to include it when ffmpeg is on `PATH`; tests
that need ffmpeg skip themselves when it is missing.

## Fonts and licences

All bundled fonts live in `src/clipper/fonts/` and are licensed under the SIL
Open Font License 1.1. Each family has its licence text next to the font files;
see `src/clipper/fonts/README.md` for the family/substitute table.

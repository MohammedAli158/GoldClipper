# `caption_config.json` reference

Load this file with `clipper --config <path>` (default `caption_config.json`).
Unknown keys, wrong types for boolean fields, bad hex colours, out-of-range
grouping values and unknown enum values are rejected with a `UserError` that
names the key and the allowed values.

The **Default** column is the value shipped in `caption_config.json`. Boolean
options can be overridden on `clipper run` with `--name` / `--no-name`; every
option has a matching `--kebab-case` flag.

## Caption options

| Key | Type | Allowed values | Default | Effect |
| --- | --- | --- | --- | --- |
| `font_family` | string | Any family reported by `clipper list-fonts` | `Arimo` | Font family used for all caption text. |
| `font_size` | integer | Positive integer | `64` | Font size in the 1080x1920 ASS coordinate space. |
| `bold` | boolean | `true`, `false` | `true` | Requests the bold face (ASS `Bold` -1/0); weight also depends on the family. |
| `text_color` | string | `#RRGGBB` | `#FFFFFF` | Colour of inactive words. |
| `highlight_color` | string | `#RRGGBB` | `#FFD700` | Colour of the active word (and ASS `SecondaryColour`). |
| `outline_color` | string | `#RRGGBB` | `#000000` | Colour of the stroke around the letters. |
| `shadow_color` | string | `#RRGGBB` | `#000000` | Colour of the drop shadow. |
| `outline_width` | number | `>= 0` | `4` | Stroke thickness (ASS `Outline`); ASS has no separate weight setting. |
| `shadow_depth` | number | `>= 0` | `2` | Shadow offset (ASS `Shadow`). |
| `highlight_active_word` | boolean | `true`, `false` | `true` | Emits one Dialogue per word and highlights the word being spoken. |
| `uppercase` | boolean | `true`, `false` | `false` | Converts caption text to uppercase. |
| `position` | string | `bottom`, `center`, `top` | `bottom` | Vertical alignment (ASS numpad 2/5/8). |
| `vertical_margin` | integer | `>= 0` | `500` | Margin from the top/bottom edge in script pixels; ignored when `center`. |
| `animation` | string | `none`, `fade`, `pop`, `scale`, `slide_up`, `bounce` | `bounce` | Entrance animation applied to caption groups. |
| `animation_duration_ms` | integer | `>= 0` | `300` | Duration of the entrance animation in milliseconds. |
| `animation_per_word` | boolean | `true`, `false` | `false` | `false` animates the group's first event only; `true` replays the animation on every word event. |
| `grouping_mode` | string | `words`, `seconds` | `words` | Chooses word-count grouping or fixed time-window grouping. |
| `words_per_group` | integer | `>= 1` | `3` | Maximum words per group in `words` mode. |
| `seconds_per_group` | number | `> 0` | `2.0` | Window length in `seconds` mode (`floor(start / seconds_per_group)`). |
| `break_on_sentence_end` | boolean | `true`, `false` | `true` | Ends the current group after a word whose text ends in `.`, `?` or `!`. |

## Transcription and selection options

| Key | Type | Allowed values | Default | Effect |
| --- | --- | --- | --- | --- |
| `chunk_minutes` | number | `> 0` | `2` | Candidate-selection transcript chunk window; chunks split at segment boundaries and adjacent windows overlap by up to 60 seconds so a clip is not cut by a boundary. |
| `whisper_model` | string | WhisperX model name (`tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`, ...) | `small` | Speech recognition model; larger is slower and usually more accurate. |
| `language` | string | ISO language code such as `en` or `hi`; empty/null lets WhisperX detect | `en` | Forced transcription language. |
| `initial_prompt` | string | Any short text | `Yeh video Hinglish mein hai, jismein Hindi aur English words mix hote hain.` | Vocabulary/spelling hint passed to Whisper; tune it for names and Hindi words. |
| `compute_type` | string | `default`, `int8`, `int8_float16`, `float16`, `float32` | `int8` | WhisperX compute precision; `int8` is the CPU-friendly choice. |
| `batch_size` | integer | Positive integer | `16` | WhisperX transcription batch size. |

## Render options

| Key | Type | Allowed values | Default | Effect |
| --- | --- | --- | --- | --- |
| `crop_smoothing` | number | `0.0` to `1.0` | `0.5` | Exponential smoothing of the face-following crop; `0` tracks directly, higher values glide more. |
| `encoder` | string | `libx264`, `nvenc` | `libx264` | Video encoder; `nvenc` is probed and falls back to `libx264` with a warning when unavailable. |

## Notes

- `font_family` is validated against the bundled fonts at startup; add licensed
  `.ttf`/`.otf` files to `src/clipper/fonts/` and rebuild to extend the list.
- `crop_smoothing` and `encoder` are part of the render cache key, so changing
  either rerenders the clips. Changing only a caption option also rerenders but
  reuses transcription, selection and snapping.
- Changing `chunk_minutes`, `whisper_model`, `language`, `initial_prompt`,
  `compute_type` or `batch_size` does not invalidate an existing render key,
  but it only takes effect when the relevant stage is recomputed (use
  `--force` or delete the cached stage).

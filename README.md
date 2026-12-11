# Image → JSON → Image prompt

This project uses the **Gemini API** to analyze an image and turn it into a
structured JSON "visual brief". The JSON contains a portable
`generation_prompt` that can be sent to any text-to-image model, plus a
`negative_prompt` and detailed metadata (subject, scene, composition, lighting,
style, colors, and text).

Most image-generation APIs accept text, not JSON. Feed them the
`generation_prompt` field; use the rest of the JSON to configure aspect ratio,
negative prompts, or your own prompt template.

## Setup

```powershell
cd C:\Users\hassa\image-to-json
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Put your key from <https://aistudio.google.com/apikey> into `.env`:

```dotenv
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-2.5-flash
```

You can also set `GEMINI_API_KEY` in your shell instead of using `.env`.

## Run

```powershell
python .\image_to_json.py .\photo.jpg
```

This writes `photo.json` next to the image and prints the generation prompt.

Choose an output location or a different Gemini model:

```powershell
python .\image_to_json.py .\photo.jpg -o .\outputs\photo.json
python .\image_to_json.py .\photo.jpg -m gemini-2.5-pro
```

Run `python .\image_to_json.py --help` for all options.

## Using the JSON

```python
import json

with open("photo.json", encoding="utf-8") as f:
    spec = json.load(f)

prompt = spec["generation_prompt"]
negative_prompt = spec["negative_prompt"]
aspect_ratio = spec["composition"]["aspect_ratio"]

# Pass `prompt` to your image generator:
# - OpenAI Images / GPT Image
# - Google Imagen
# - Flux, SDXL, or Stable Diffusion
# - ComfyUI or any other text-to-image service
#
# If the model supports negative prompts (e.g. SDXL/Flux), also pass
# `negative_prompt`. Otherwise, use `prompt` by itself.
```

## Output fields

| Field | Purpose |
| --- | --- |
| `generation_prompt` | Standalone prompt for any text-to-image model |
| `negative_prompt` | Artifacts and unwanted details to avoid |
| `subject` | Main subject, appearance, pose, clothing/surface, expression |
| `objects` | Important secondary objects |
| `scene` | Location, time, weather, background, depth layers |
| `composition` | Shot type, angle, lens, layout, focal point, aspect ratio |
| `lighting` | Type, direction, quality, color temperature, mood |
| `style` | Medium, genre, visual style, rendering details, color palette |
| `text_in_image` | Visible text, its location, and lettering style |
| `details` | High-value visual details to preserve |
| `schema_version` | Version of the output format |

## Notes

- Supported inputs: JPEG, PNG, WebP, HEIC, and HEIF up to about 20 MB.
- The default model is `gemini-2.5-flash`. Use `gemini-2.5-pro` if you want
  more detailed analysis, or set `GEMINI_MODEL` in `.env`.
- The image is sent to Google's Gemini API for analysis. Don't use images you
  aren't allowed to upload.
- `.env` is ignored by git so your API key is not committed.
- If Gemini responds with invalid JSON, the script prints the beginning of the
  response to help with troubleshooting.

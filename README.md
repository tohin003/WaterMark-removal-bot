# Watermark Removal BOT

A terminal tool that batch-removes a watermark from a folder of images. You mark
the watermark's location once using a small in-browser coordinate picker, then the
script applies that same region to every image in the folder and writes cleaned
copies to a `cleaned/` subfolder.

It ships with **four removal engines** so you can trade off speed, quality, and
cost:

| Engine    | Needs API key? | What it does |
|-----------|:--------------:|--------------|
| `gemini`  | No (default)   | De-overlays the watermark by modeling it across the whole folder, then runs a residue-cleanup pass. Best for the semi-transparent "Gemini"-style overlay watermarks. |
| `opencv`  | No             | Classic Telea inpainting over the selected region. Fast, fully local. |
| `gpt`     | Yes            | Sends a local crop + mask to OpenAI's image edit model to reconstruct the area. |
| `hybrid`  | Yes            | Tries `gpt`, and falls back to `opencv` if the model made no visible change. |

The default engine is `gemini`, which runs **entirely locally and needs no API key**.

---

## Requirements

- **Python 3.11** (developed against 3.11.13)
- A modern web browser (to open the coordinate picker)
- macOS / Linux / Windows

## Setup

```bash
# 1. Clone
git clone https://github.com/tohin003/WaterMark-removal-bot.git
cd WaterMark-removal-bot

# 2. Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### (Optional) OpenAI API key — only for the `gpt` / `hybrid` engines

The default `gemini` engine needs no key. If you want to use the `gpt` or
`hybrid` engines, set your OpenAI key as an environment variable:

```bash
export OPENAI_API_KEY="sk-..."      # Windows (PowerShell): $env:OPENAI_API_KEY="sk-..."
```

The script reads it from the environment — no keys are stored in the code.

---

## Usage

```bash
python remove_watermark.py
```

What happens:

1. The script auto-opens **`coordinate_picker.html`** in your browser.
2. In the picker, drag a box over the watermark to get its coordinates. Copy the
   result — it looks like `x,y,w,h` (or `x,y,w,h,img_w,img_h` if your images vary
   in size).
3. Back in the terminal, paste the **full path to your image folder** when asked.
4. Paste the **coordinates** when asked.
5. The script processes every `.png` / `.jpg` / `.jpeg` in the folder and saves the
   results to a new `cleaned/` subfolder (files named `TH01.png`, `TH02.png`, …).

### Choosing an engine

Set the `WATERMARK_ENGINE` environment variable (defaults to `gemini`):

```bash
WATERMARK_ENGINE=opencv python remove_watermark.py
WATERMARK_ENGINE=gpt    python remove_watermark.py     # requires OPENAI_API_KEY
WATERMARK_ENGINE=hybrid python remove_watermark.py     # requires OPENAI_API_KEY
```

### Coordinate formats

- `x,y,w,h` — uses the first image's dimensions as the reference.
- `x,y,w,h,img_w,img_h` — includes the reference image size, so the box is scaled
  correctly when your folder mixes different image dimensions.

### Tuning (gemini engine)

You can nudge the gemini de-overlay strength without editing code:

```bash
GEMINI_WATERMARK_STRENGTH=0.95 python remove_watermark.py
```

---

## Project layout

```
.
├── remove_watermark.py     # Main batch-processing script (all engines)
├── coordinate_picker.html  # In-browser tool to pick the watermark box
├── requirements.txt        # Python dependencies
└── README.md
```

## Notes

- Output is always written to a `cleaned/` subfolder inside your image folder —
  your originals are never modified.
- The virtual environment (`.venv/`) is intentionally **not** committed; recreate
  it with the setup steps above.

# 🖼️ Multilingual Image Caption Generator

A production-ready AI application that:

1. Generates an **English caption** for an uploaded image using the pretrained
   **BLIP** model (`Salesforce/blip-image-captioning-base`).
2. **Translates** the caption into an Indian language (Hindi, Telugu, Tamil,
   Kannada, or Malayalam) using the pretrained **NLLB-200** model.
3. Converts the translated caption into **speech** (gTTS) — playable and
   downloadable as an MP3.
4. Exports a **PDF report** containing the image, both captions, the
   selected language, and a timestamp.

No custom model training, no dataset downloads, and no `train.py` — every
model is pretrained and ready to use immediately after installing
dependencies.

---

## ✨ Features

- Clean, professional Streamlit UI with clear sections and loading indicators
- Pretrained BLIP image captioning (PyTorch, via Hugging Face Transformers)
- Pretrained NLLB-200 translation covering Hindi, Telugu, Tamil, Kannada,
  Malayalam
- Text-to-speech playback and MP3 download
- One-click PDF export (image + captions + timestamp) via ReportLab
- Modular, typed, logged, production-ready Python codebase

---

## 🗂️ Project Structure

```
multilingual-image-caption-generator/
│
├── app.py                  # Streamlit UI and orchestration
├── caption_generator.py    # Pretrained BLIP image captioning
├── translator.py           # Pretrained NLLB-200 translation
├── speech.py                # gTTS text-to-speech
├── pdf_export.py             # ReportLab PDF report generation
├── utils.py                  # Shared helpers, logging, filesystem utils
├── requirements.txt
├── README.md
├── assets/                   # Static assets (kept empty by default)
├── outputs/                  # Generated images/audio/PDFs at runtime
└── models/                   # Optional local model cache directory
```

---

## ✅ Requirements

- Python **3.11**
- ~4 GB free disk space (for downloading pretrained model weights on first run)
- Internet connection (required the first time models are downloaded, and
  for gTTS speech synthesis, which calls Google's TTS service)

---

## 🚀 Installation

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd multilingual-image-caption-generator
```

### 2. Create and activate a virtual environment

**macOS / Linux:**

```bash
python3.11 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**

```powershell
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** The first run will automatically download the BLIP (~990 MB)
> and NLLB-200-distilled-600M (~2.4 GB) model weights from Hugging Face.
> This may take a few minutes depending on your connection. Subsequent
> runs use the local Hugging Face cache and start much faster.

### 4. Run the app locally

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 🧭 How to Use

1. **Upload** an image (JPG, JPEG, PNG, or WEBP) in the *Upload Image* section.
2. Click **Generate English Caption** to run the BLIP model.
3. Choose a target language from the dropdown and click **Translate Caption**.
4. Click **Generate Audio** to synthesize and play the translated caption,
   with an option to download the MP3.
5. Click **Generate PDF Report** to build a downloadable PDF containing the
   image, both captions, the selected language, and a timestamp.

---

## ⚙️ Configuration Notes

- Models run on **GPU automatically if available** (`torch.cuda.is_available()`),
  otherwise they fall back to CPU. No configuration is required.
- Generated files (uploaded image copies, audio, PDFs) are stored in
  `outputs/`. The app automatically prunes old files once more than 50
  accumulate, to prevent unbounded disk growth.
- Model weights are cached by Hugging Face's default cache mechanism
  (typically `~/.cache/huggingface`). The `models/` folder is provided as an
  optional location if you prefer to redirect the cache there by setting the
  `HF_HOME` environment variable before running the app:

  ```bash
  export HF_HOME=./models   # macOS/Linux
  set HF_HOME=.\models      # Windows
  ```

---

## 🐛 Troubleshooting

| Issue | Likely Cause / Fix |
|---|---|
| `RuntimeError: Could not load the image captioning model` | Check internet connection; the model needs to download on first run. |
| gTTS / speech generation fails | gTTS requires internet access to reach Google's TTS API. Check connectivity/firewall. |
| Slow first response | Expected — pretrained model weights are being downloaded/loaded. Subsequent requests are fast. |
| Out-of-memory on CPU-only machines | Close other memory-heavy applications; NLLB-200-distilled-600M needs ~2–3 GB RAM. |

---

## ☁️ Deployment

### Option A: Streamlit Community Cloud

1. Push this project to a public (or private, with access granted) GitHub
   repository, including `requirements.txt`.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
3. Click **New app**, select your repository, branch, and set the main file
   path to `app.py`.
4. Click **Deploy**. Streamlit Cloud will install `requirements.txt`
   automatically and launch the app.
5. **Note:** Streamlit Community Cloud instances have limited RAM (typically
   ~1 GB on the free tier). If you hit memory limits, consider using a
   smaller translation model or deploying on Hugging Face Spaces with a
   larger hardware tier instead.

### Option B: Hugging Face Spaces

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Streamlit** as the Space SDK.
3. Upload all project files (`app.py`, the other `.py` modules,
   `requirements.txt`, and the `assets/`, `outputs/`, `models/` folders) or
   push via Git:

   ```bash
   git clone https://huggingface.co/spaces/<your-username>/<your-space-name>
   cd <your-space-name>
   # copy all project files into this folder
   git add .
   git commit -m "Initial deployment"
   git push
   ```

4. The Space will automatically build using `requirements.txt` and launch
   `app.py`.
5. For faster inference, select a GPU hardware tier in the Space settings
   (optional — the app works on CPU as well).

---

## 🔒 Notes on Models Used

| Task | Model | Source |
|---|---|---|
| Image Captioning | `Salesforce/blip-image-captioning-base` | Hugging Face Hub |
| Translation | `facebook/nllb-200-distilled-600M` | Hugging Face Hub |
| Speech Synthesis | Google Text-to-Speech (via `gTTS`) | Google TTS API |

All models are used strictly for **inference** — no fine-tuning, no custom
architectures, and no dataset downloads are involved.

---

## 📜 License

This project is provided as-is for educational and demonstration purposes.
Refer to each pretrained model's individual license on the Hugging Face Hub
before commercial use.

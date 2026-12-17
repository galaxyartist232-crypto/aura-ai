# AURA AI — EcoVision + MindMap

A responsive Python/Streamlit website for Android browsers, tablets and computers.

## Features
- **EcoVision AI:** upload a photo and ask Gemini multimodal AI to classify visible household waste into broad categories and give cautious sorting guidance.
- **MindMap AI:** enter a topic or upload PDF/DOCX/TXT/MD study material to generate notes, a mind-map SVG and multiple-choice questions.
- **Downloads:** export the mind map as SVG and notes as TXT.
- **Responsive interface:** Streamlit layout works in mobile and desktop browsers.

## Deploy online (recommended: Streamlit Community Cloud)
1. Create/sign in to GitHub.
2. Create a new repository named `aura-ai`.
3. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
4. Open https://share.streamlit.io and sign in with GitHub.
5. Choose **Create app**, select your repository, branch `main`, and main file `app.py`.
6. In app settings / Secrets, add:
   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   ```
7. Deploy. Streamlit will provide a public `*.streamlit.app` URL.

Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

## Run locally
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set your API key:
- Windows PowerShell: `$env:GEMINI_API_KEY="YOUR_KEY"`
- macOS/Linux: `export GEMINI_API_KEY="YOUR_KEY"`

Then:
```bash
streamlit run app.py
```

## Android
The easiest route is to deploy to Streamlit Community Cloud and open the public URL in Chrome on Android. No local Python installation is required on the phone.

## Important
- A Gemini API key is required for live AI analysis and generation. Add it using Streamlit Secrets in the deployed app; never put the key directly in public source code.
- API usage may have limits or costs depending on the provider's current terms.
- AI can make mistakes. Verify study content against class materials and follow local waste-disposal rules.
- Scanned PDFs may contain images rather than selectable text; OCR is not included in this starter build.

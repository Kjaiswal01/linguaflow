# LinguaFlow

Multilingual Translation & Transformer Intelligence Platform

## Problem
Most translation systems show only the final sentence. LinguaFlow lets users inspect actual model tokens and track translation performance.

## Features
- Translate between 23 selectable languages with Meta's NLLB-200 distilled 600M model, converted to INT8.
- Inspect source and generated subword tokens and their IDs.
- Replay the completed output token by token.
- Track measured inference latency, token counts and failure counts for the current session.
- Export session metrics as CSV and explore supported languages.

## Technology
Python, Streamlit, CTranslate2, Hugging Face Transformers and Pandas.

## Architecture
Text and language selection → tokenizer → pretrained encoder-decoder Transformer → translation and token metadata → session analytics.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deployment
Push this project to GitHub. Create a Streamlit Community Cloud app using app.py as the entrypoint and Python 3.11. The quantized model downloads on the first request and may take several minutes. It requires no Hugging Face paid API or token. Free hosting resource limits may still affect inference.

## Model and limitations
Original model: https://huggingface.co/facebook/nllb-200-distilled-600M

INT8 conversion: https://huggingface.co/pulkitchowdry/nllb-600m-ct2-int8

This is an educational, non-commercial research MVP using a pretrained model under its original CC BY-NC 4.0 license. We have not trained a new model. Token replay uses the completed output, not a live autoregressive stream. The architecture diagram is conceptual; attention extraction and FLORES-200 benchmark evaluation are future work. Latency excludes model loading and is not a quality metric. Session history is temporary, and long translations may be truncated. No synthetic performance data is included.

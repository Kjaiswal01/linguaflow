# LinguaFlow 🌐

**Learn how AI translates languages — not just what it translates.**

[Open the live Streamlit application](https://linguaflow-kjaiswal.streamlit.app/)

## About the project

Most translation apps give you a translated sentence without explaining how it was generated. LinguaFlow is an interactive educational dashboard that lets you translate text, explore how an AI language model processes it, and measure how long the translation takes.

It uses a real pretrained multilingual AI model, not hardcoded translations or simulated performance numbers.

## What you can do

| Feature | What it means in simple words |
| --- | --- |
| Translation playground | Translate text between 23 selectable languages. |
| Transformer explorer | See how text is split into tokens (small pieces of text). |
| Token replay | Explore the actual translated output one token at a time. |
| Model analytics | See measured translation time, token counts and session statistics. |
| Language explorer | Browse and search supported languages and their codes. |
| CSV export | Download your session's translation metrics. |

## Project architecture

```mermaid
flowchart TD
    A[User enters text and selects languages] --> B[Streamlit web interface]
    B --> C[Tokenizer: splits text into small pieces]
    C --> D[NLLB encoder: understands input context]
    D --> E[NLLB decoder: generates translated tokens]
    E --> F[Convert tokens into readable text]
    F --> G[Translation dashboard]
    E --> H[Output token replay]
    C --> I[Session metrics]
    E --> I
    I --> J[Analytics and CSV export]
```

### How it works

1. **Input:** The user types text and chooses a source and target language.
2. **Tokenization:** The tokenizer breaks the sentence into smaller pieces and converts them into numeric IDs the model can understand.
3. **Encoder:** The AI model processes those pieces to understand the input in context.
4. **Decoder:** The model generates tokens in the target language.
5. **Output:** The tokens are converted back into readable translated text.
6. **Analytics:** The dashboard displays the result and records measured inference time and token counts.

## Project screenshots

These screenshots were captured from the working deployed application.

### 1. Translation playground

![Live translation dashboard showing English to Hindi translation and measured performance](translation.jpg)

### 2. Transformer explorer and token replay

![Transformer explorer showing actual output token replay and conceptual architecture](transformer.jpg)

### 3. Model analytics

![Analytics dashboard showing measured inference data from a real translation request](analytics.jpg)

### 4. Language explorer

![Searchable list of supported languages and language codes](languages.jpg)

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python | Application logic |
| Streamlit | Interactive web dashboard and free deployment |
| NLLB-200 distilled 600M | Pretrained multilingual translation model |
| CTranslate2 (INT8) | Efficient CPU inference using a compressed model |
| Hugging Face Transformers | Tokenizer and model access |
| Pandas | Session analytics and CSV export |
| GitHub | Source code and version control |

## Example translation

**Input (English):** I love learning new languages.

**Output (Hindi):** मुझे नई भाषाएं सीखना बहुत पसंद है।

In this example run, measured inference took approximately **0.58 seconds**. This is a single observed request, not a benchmark or accuracy score. Model loading time is excluded.

## Run on your computer

Clone the repository and install the required packages (Python 3.11 recommended):

```bash
git clone https://github.com/Kjaiswal01/linguaflow.git
cd linguaflow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with ` .venv\Scripts\activate ` instead. Open the local URL displayed in your terminal. The model downloads on the first translation request, so it can take a few minutes.

## Deployment

Hosted on **Streamlit Community Cloud** with `app.py` as the entry point. No paid Hugging Face inference API or API key is required. Free hosting resource limits can affect startup and inference.

**Live project:** https://linguaflow-kjaiswal.streamlit.app/

## Limitations and future improvements

- This project uses a pretrained model; it does not train a new translation model.
- Token replay displays the completed output step by step, not a live stream of the decoder's internal operations.
- The architecture visualization is conceptual, not extracted attention weights.
- Session analytics are temporary; latency is not translation accuracy.
- Long translations may be truncated. Formal benchmark evaluation and actual attention visualization are future improvements.
- The model is licensed for non-commercial use under CC BY-NC 4.0; this is an educational project.

## Model references

- [Meta NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
- [CTranslate2 INT8 model conversion](https://huggingface.co/pulkitchowdry/nllb-600m-ct2-int8)

---

Developed by [Kshitij Jaiswal](https://github.com/Kjaiswal01).

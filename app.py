import time
from datetime import datetime

import pandas as pd
import streamlit as st

MODEL = "facebook/nllb-200-distilled-600M"
LANGUAGES = {
    "English": "eng_Latn", "Hindi": "hin_Deva", "Bengali": "ben_Beng",
    "Tamil": "tam_Taml", "Telugu": "tel_Telu", "Marathi": "mar_Deva",
    "Gujarati": "guj_Gujr", "Punjabi": "pan_Guru", "Urdu": "urd_Arab",
    "Kannada": "kan_Knda", "Malayalam": "mal_Mlym", "French": "fra_Latn",
    "Spanish": "spa_Latn", "German": "deu_Latn", "Arabic": "arb_Arab",
    "Chinese (Simplified)": "zho_Hans", "Japanese": "jpn_Jpan",
    "Korean": "kor_Hang", "Russian": "rus_Cyrl", "Italian": "ita_Latn",
    "Portuguese": "por_Latn", "Nepali": "npi_Deva", "Odia": "ory_Orya",
}

st.set_page_config(page_title="LinguaFlow", page_icon="🌐", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1250px; padding-top: 2rem;}
[data-testid="stMetric"] {background: #142236; border: 1px solid #263b57;
border-radius: 14px; padding: 15px;}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {color: #edf5ff;}
.hero {background: linear-gradient(110deg,#172941,#173c43);
padding: 24px 27px; border-radius: 18px; border: 1px solid #355166;
margin-bottom: 20px; color: #eef8ff;}
.hero h1 {font-size: 38px; margin: 0; padding: 0; color: #eef8ff;}
.hero p {margin: 8px 0 0; color: #c5dce9;}
.token {display:inline-block; padding:7px 10px; margin:3px;
border-radius:8px; background:#173e4d; border:1px solid #327182;
color:#dcf7fd; font-family:monospace;}
</style>
<div class="hero"><h1>LinguaFlow</h1><p>Multilingual translation &amp; Transformer intelligence</p></div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model():
    import ctranslate2
    from huggingface_hub import snapshot_download

    model_path = snapshot_download("pulkitchowdry/nllb-600m-ct2-int8")
    return ctranslate2.Translator(model_path, device="cpu", compute_type="int8",
                                inter_threads=1, intra_threads=2)

def translate(text, source, target):
    from transformers import AutoTokenizer
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, src_lang=LANGUAGES[source])
    start = time.perf_counter()
    source_ids = tokenizer(text).input_ids
    if len(source_ids) > 512:
        raise ValueError("Please enter a shorter sentence (maximum 512 model tokens).")
    source_tokens = tokenizer.convert_ids_to_tokens(source_ids)
    output = model.translate_batch(
        [source_tokens], target_prefix=[[LANGUAGES[target]]],
        beam_size=1, max_decoding_length=128
    )[0].hypotheses[0]
    seconds = time.perf_counter() - start
    output_ids = [i for i in tokenizer.convert_tokens_to_ids(output)
                  if i not in tokenizer.all_special_ids]
    result = tokenizer.decode(output_ids, skip_special_tokens=True)
    return {
        "text": text, "translation": result, "source": source, "target": target,
        "source_tokens": source_tokens,
        "output_tokens": tokenizer.convert_ids_to_tokens(output_ids),
        "output_ids": output_ids,
        "prefixes": [tokenizer.decode(output_ids[:i], skip_special_tokens=True)
                     for i in range(1, len(output_ids)+1)],
        "seconds": round(seconds, 3),
        "input_count": len(source_ids), "output_count": len(output_ids),
        "limit_reached": len(output) >= 127,
        "time": datetime.now().isoformat(timespec="seconds"),
    }

if "history" not in st.session_state:
    st.session_state.history = []
if "result" not in st.session_state:
    st.session_state.result = None
if "failures" not in st.session_state:
    st.session_state.failures = 0

with st.sidebar:
    st.title("🌐 LinguaFlow")
    st.caption("NLP research studio")
    page = st.radio("Workspace", ["Translation", "Transformer explorer", "Analytics", "Languages"])
    st.divider()
    st.markdown("**Model**")
    st.code("NLLB-200 distilled 600M · INT8", language=None)
    st.caption("Educational, non-commercial research model. First translation downloads a public model; no paid API is used.")
    st.caption("23 languages available in this interface.")

result = st.session_state.result

if page == "Translation":
    st.subheader("Translation playground")
    st.caption("Real neural machine translation · no generated demo metrics")
    left, right = st.columns(2)
    with left:
        source = st.selectbox("Source language", LANGUAGES.keys())
        text = st.text_area("Source text", "I love learning new languages.", height=170, max_chars=1200)
    with right:
        target = st.selectbox("Target language", LANGUAGES.keys(), index=1)
        st.text_area("Latest translated output", result["translation"] if result else "",
                     height=170, disabled=True, key=f"output-{len(st.session_state.history)}")
    if st.button("Translate text", type="primary", use_container_width=True):
        if not text.strip() or source == target:
            st.warning("Enter text and choose two different languages.")
        else:
            try:
                with st.spinner("Loading the real model and translating. First run may be slow…"):
                    result = translate(text.strip(), source, target)
                st.session_state.result = result
                st.session_state.history.append(result)
                st.rerun()
            except Exception as error:
                st.session_state.failures += 1
                st.error(f"Translation failed: {error}")
    if result:
        st.caption(f"Latest result: {result['source']} → {result['target']}")
        a, b, c, d = st.columns(4)
        a.metric("Inference time", f"{result['seconds']} s")
        b.metric("Input tokens", result["input_count"])
        c.metric("Output tokens", result["output_count"])
        d.metric("Output tokens/s", round(result["output_count"] / max(result["seconds"], .001), 2))
        if result["limit_reached"]:
            st.warning("Output may have reached the generation limit and could be incomplete.")
        st.info("Open Transformer explorer to inspect actual model tokens and replay the generated sequence.")

elif page == "Transformer explorer":
    st.subheader("Encoder–decoder explorer")
    a, b, c = st.columns(3)
    a.info("**1. Tokenizer**\n\nText → subword IDs")
    b.info("**2. Encoder**\n\nBuilds contextual representations")
    c.info("**3. Decoder**\n\nPredicts output tokens")
    st.caption("Conceptual architecture, not a visualization of hidden states or attention weights.")
    if not result:
        st.info("Run a translation first to inspect real model tokens.")
    else:
        st.markdown("**Source sequence (including language and special tokens)**")
        st.code("  |  ".join(result["source_tokens"]), language=None)
        st.markdown("**Decoder replay**")
        st.caption("Replay of completed model output, not live decoding or an attention map.")
        count = result["output_count"]
        if count:
            step = st.slider("Generated tokens to reveal", 0, count, count)
            st.progress(step/count)
            st.code("  |  ".join(result["output_tokens"][:step]) or "Waiting for tokens", language=None)
            st.success(result["prefixes"][step-1] if step else "No tokens revealed")
            st.dataframe(pd.DataFrame({"Token": result["output_tokens"][:step],
                                       "Token ID": result["output_ids"][:step]}),
                         hide_index=True, use_container_width=True)
        else:
            st.warning("No output tokens were produced.")

elif page == "Analytics":
    st.subheader("Session analytics")
    history = st.session_state.history
    a,b,c = st.columns(3)
    a.metric("Successful translations", len(history))
    b.metric("Failed requests", st.session_state.failures)
    c.metric("Mean inference time", f"{sum(r['seconds'] for r in history)/len(history):.2f} s" if history else "—")
    st.caption("Measured during this session; excludes initial model loading. No fabricated scores or benchmark results.")
    if history:
        data = pd.DataFrame(history)[["time", "source", "target", "seconds", "input_count", "output_count"]]
        st.bar_chart(data.groupby("target")["seconds"].mean(), y_label="Mean latency (s)")
        st.dataframe(data, hide_index=True, use_container_width=True)
        st.download_button("Export session metrics", data.to_csv(index=False), "translation_metrics.csv", "text/csv")
    else:
        st.info("Your analytics will appear after the first successful translation.")
    if st.button("Clear session data"):
        st.session_state.history = []
        st.session_state.result = None
        st.session_state.failures = 0
        st.rerun()

else:
    st.subheader("Language intelligence explorer")
    st.caption("Languages exposed by this app, from the larger NLLB-200 model vocabulary.")
    table = pd.DataFrame({"Language": list(LANGUAGES), "NLLB language code": list(LANGUAGES.values())})
    query = st.text_input("Find a language")
    st.dataframe(table[table["Language"].str.contains(query, case=False, regex=False)], hide_index=True, use_container_width=True)
    st.info("Translation quality varies by language and domain. Accuracy has not been benchmarked in this MVP.")

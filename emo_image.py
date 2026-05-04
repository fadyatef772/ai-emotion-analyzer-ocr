import os
import streamlit as st
import torch
import pickle
import requests
from PIL import Image
import io
import base64
import pandas as pd
import plotly.express as px

# ───────────── Page Config ─────────────
st.set_page_config(
    page_title="AI Emotion Analyzer with Image OCR",
    page_icon="🧠",
    layout="wide"
)

# ───────────── Dark Mode + Custom CSS ─────────────
st.markdown("""
<style>

.stApp {
    background-color:#0e1117;
    color:white;
}

.title {
    font-size:42px;
    font-weight:bold;
    text-align:center;
}

.subtitle {
    font-size:16px;
    text-align:center;
    color:#aaaaaa;
    margin-bottom: 20px;
}

.result-card {
    background:#1c1f26;
    padding:25px;
    border-radius:15px;
    border-left:6px solid #ff8c00;
    margin-bottom: 15px;
}

.prediction-text {
    color:#ff8c00;
    font-size:30px;
    font-weight:bold;
}

.confidence-title {
    color:white;
    font-weight:600;
}

.section-title {
    color:#ff8c00;
    font-size:22px;
    font-weight:bold;
    margin-top: 20px;
    margin-bottom: 10px;
}

.extracted-text-box {
    color:white;
    padding: 15px;
    background: #1c1f26;
    border-radius: 10px;
    margin-bottom: 10px;
    white-space: pre-wrap;
    border-left: 4px solid #ff8c00;
}

textarea {
    background:#1c1f26 !important;
    color:white !important;
}

.stButton>button {
    background-color:#ff8c00;
    color:white;
    border:none;
    border-radius:8px;
    font-weight:bold;
}

.stButton>button:hover {
    background-color:#e07b00;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ───────────── Load Model ─────────────
@st.cache_resource
def load_emotion_model():
    path = r"D:\Ai and ML NTI\Emotions Project\best_emotion_model_bert.pkl"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)
    model = checkpoint["model"]
    tokenizer = checkpoint["tokenizer"]
    label2id = checkpoint["label2id"]
    id2label = {v: k for k, v in label2id.items()}
    model.to(device)
    model.eval()
    return model, tokenizer, id2label, device

# ───────────── Emojis ─────────────
emotion_emoji = {
    "anger": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "joy": "😄",
    "neutral": "😐",
    "sadness": "😢",
    "shame": "😳",
    "surprise": "😲"
}

# ───────────── Prediction ─────────────
def predict_emotion(text, model, tokenizer, id2label, device):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    pred_id = int(torch.argmax(logits))
    emotion = id2label[pred_id]
    return emotion, probs

# ───────────── Text Extraction via Qwen API ─────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

def extract_text_from_image_qwen(image_file):
    image_bytes = image_file.read()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "Emotion OCR App"
    }
    payload = {
        "model": "qwen/qwen3.5-9b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract ONLY the text from this image."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
                ]
            }
        ]
    }

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code == 200:
        result = response.json()
        return result["choices"][0]["message"]["content"]
    else:
        return f"Error {response.status_code}: {response.text}"

# ───────────── Main App ─────────────
st.markdown("<div class='title'>🧠 AI Emotion Analyzer with Image OCR</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload an image to extract text and analyze its emotion using Qwen + BERT</div>", unsafe_allow_html=True)

st.write("")

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Image", width=700)

    if st.button("🔍 Extract Text & Analyze Emotion"):
        with st.spinner("Extracting text from image..."):
            extracted_text = extract_text_from_image_qwen(uploaded_file)

        if extracted_text.strip():
            st.markdown("<div class='section-title'>📝 Extracted Text</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='extracted-text-box'>{extracted_text}</div>", unsafe_allow_html=True)

            model, tokenizer, id2label, device = load_emotion_model()
            with st.spinner("Analyzing emotion using local model..."):
                emotion, probs = predict_emotion(extracted_text, model, tokenizer, id2label, device)

            emoji = emotion_emoji.get(emotion, "")

            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown(
                    f"""
                    <div class='result-card'>
                        <span class='prediction-text'>{emoji} {emotion.upper()}</span>
                    </div>
                    """, unsafe_allow_html=True
                )

            with col2:
                st.markdown("<h3 class='confidence-title'>📊 Confidence Scores</h3>", unsafe_allow_html=True)

                prob_dict = {id2label[i]: float(probs[i]) for i in range(len(probs))}
                df = pd.DataFrame(prob_dict.items(), columns=["Emotion", "Probability"])

                fig = px.bar(
                    df,
                    x="Emotion",
                    y="Probability",
                    color="Probability",
                    color_continuous_scale="Oranges",
                    range_y=[0, 1],
                    title=""
                )

                fig.update_layout(
                    plot_bgcolor='#0e1117',
                    paper_bgcolor='#0e1117',
                    font_color='white',
                    coloraxis_showscale=False,
                    xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=True, gridcolor='gray')
                )

                st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("No text extracted from image.")
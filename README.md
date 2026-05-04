# 🧠 AI Emotion Analyzer with Image OCR

> An end-to-end AI web application that extracts text from images using a vision-language OCR model (Qwen via OpenRouter) and classifies the emotional tone of that text using a locally fine-tuned BERT transformer model — all wrapped in a dark-mode Streamlit UI.

---

## 📌 Project Overview

**AI Emotion Analyzer with Image OCR** combines computer vision, NLP, and deep learning in a single production-style pipeline. A user uploads an image, the app extracts the text it contains, and a locally saved BERT model predicts one of eight human emotions from that text — displaying the result alongside an interactive confidence chart.

This project demonstrates a full AI engineering workflow: data ingestion → model inference → API integration → UI delivery.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🖼️ Image Upload | Supports PNG, JPG, JPEG |
| 🔍 Vision OCR | Extracts text using Qwen vision-language model via OpenRouter API |
| 🤖 BERT Inference | Classifies emotion locally using a fine-tuned BERT checkpoint |
| 😠 Emotion Labels | anger, disgust, fear, joy, neutral, sadness, shame, surprise |
| 📊 Confidence Chart | Interactive Plotly bar chart of probability scores per class |
| 🎨 Dark Mode UI | Custom CSS dark theme built with Streamlit |

---

## 🏗️ Project Architecture

```
Image Upload
     │
     ▼
┌─────────────────────┐
│  Qwen Vision Model  │  ◄── OpenRouter API (OCR)
│  (qwen/qwen3.5-9b)  │
└─────────────────────┘
     │  Extracted Text
     ▼
┌─────────────────────┐
│  BERT Classifier    │  ◄── Local .pkl checkpoint
│  (fine-tuned)       │
└─────────────────────┘
     │  Emotion + Probabilities
     ▼
┌─────────────────────┐
│  Streamlit UI       │  ◄── Plotly chart, dark theme
└─────────────────────┘
```

---

## 🗂️ Folder Structure

```
ai-emotion-analyzer-ocr/
│
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Files excluded from version control
├── .env.example                    # Template for environment variables
│
├── models/
│   └── best_emotion_model_bert.pkl # Fine-tuned BERT model checkpoint
│
├── assets/
│   └── demo_screenshot.png         # Screenshot for README / portfolio
│
└── notebooks/
    └── EmoWithBert_improved.ipynb  # Model training and experimentation
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| UI Framework | Streamlit |
| Deep Learning | PyTorch |
| NLP Model | BERT (fine-tuned via HuggingFace Transformers) |
| OCR / Vision | Qwen3.5-9B via OpenRouter API |
| Visualization | Plotly Express |
| Image Processing | Pillow (PIL) |
| Data Handling | Pandas |
| Environment | python-dotenv |

---

## 📋 Emotion Labels

The BERT classifier predicts one of eight emotion classes:

```
anger  •  disgust  •  fear  •  joy  •  neutral  •  sadness  •  shame  •  surprise
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/ai-emotion-analyzer-ocr.git
cd ai-emotion-analyzer-ocr
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and add your OpenRouter API key:

```
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### 5. Place your model checkpoint

Copy your trained model file into the `models/` directory:

```
models/best_emotion_model_bert.pkl
```

---

## 🚀 Running the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 🔐 Environment Variables

| Variable | Description | Required |
|---|---|---|
| `OPENROUTER_API_KEY` | Your API key from [openrouter.ai](https://openrouter.ai) | Yes |

> **Never commit your `.env` file to GitHub.** It is excluded via `.gitignore`.
> If you accidentally committed a key, revoke it immediately in your OpenRouter dashboard and generate a new one.

---

## 🔑 Security Notes

- API keys must be stored in `.env` — never hardcoded in source files
- The `.env` file is excluded from version control via `.gitignore`
- Use `.env.example` as a safe template to share the expected variable names
- If a key was already pushed to a public repo, **treat it as compromised** — revoke and regenerate it immediately

---

## 📦 Model Checkpoint Note

The BERT model is loaded from a local `.pkl` file. The path in `app.py` uses a **relative path**:

```python
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_emotion_model_bert.pkl")
```

> Do **not** hardcode absolute Windows paths like `D:\...`. Relative paths make the project portable across machines and operating systems.

Because `.pkl` files can be large, consider adding them to `.gitignore` and distributing the model separately (e.g., HuggingFace Hub, Google Drive, or GitHub Releases).

---

## 📖 Usage

1. Open the app at `http://localhost:8501`
2. Click **"Browse files"** and upload a PNG, JPG, or JPEG image containing text
3. Preview the uploaded image in the UI
4. Click **"Extract Text & Analyze Emotion"**
5. Wait for OCR extraction (Qwen API call)
6. Read the extracted text displayed on screen
7. View the predicted emotion label with its emoji
8. Explore the interactive confidence bar chart for all 8 emotion classes

---

## 🔮 Future Improvements

- [ ] Add support for multi-language OCR
- [ ] Allow manual text input as an alternative to image upload
- [ ] Add a history panel showing previous predictions in the session
- [ ] Export results as CSV or PDF report
- [ ] Deploy to Streamlit Community Cloud or HuggingFace Spaces
- [ ] Replace `.pkl` checkpoint with a proper HuggingFace `saved_model` directory
- [ ] Add unit tests for the prediction and OCR functions
- [ ] Support PDF uploads in addition to images
- [ ] Add a confidence threshold filter to flag low-certainty predictions

---

## 🎓 About This Project

This project was built as part of an AI & Machine Learning training program to demonstrate an end-to-end applied AI workflow. It integrates:

- A **vision-language model** (Qwen via OpenRouter) for OCR
- A **locally fine-tuned BERT transformer** for emotion classification
- A **production-style Streamlit UI** with dark mode, interactive charts, and responsive layout

It showcases skills in: NLP, computer vision, API integration, model deployment, and building AI-powered web applications.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙋 Author

**Emad Mansour**
AI & Machine Learning Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/your-profile)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat&logo=github)](https://github.com/your-username)

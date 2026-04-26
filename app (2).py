"""
Medical AI Chatbot - Flask Backend
Dataset: 256K doctor-patient Q&A pairs (dialogues.parquet)
Method: TF-IDF + Cosine Similarity with improved matching
"""

import os
import re
import pickle
import logging
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Config ───────────────────────────────────────────────────────────────────
DATASET_PATH = os.environ.get("DATASET_PATH", "dialogues.parquet")
CACHE_PATH   = os.environ.get("CACHE_PATH",   "tfidf_cache.pkl")
MAX_FEATURES = 20000          # increased vocab size for better coverage
NGRAM_RANGE  = (1, 3)         # unigrams + bigrams + trigrams for better phrase matching
TOP_K        = 10             # more candidates to consider
MIN_SCORE    = 0.10           # slightly lower threshold so we get results

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, origins=[
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:5174",
    "http://localhost:4000",
])

# ─── Global model state ───────────────────────────────────────────────────────
df                   = None
vectorizer_q         = None   # trained on Patient questions
vectorizer_d         = None   # trained on Description field
tfidf_matrix_q       = None
tfidf_matrix_d       = None


# ─── Medical keyword extractor ────────────────────────────────────────────────
# Common symptoms / conditions — used to boost exact keyword matches
MEDICAL_KEYWORDS = {
    "mouth ulcer", "ulcer", "canker sore", "fever", "headache", "cold", "cough",
    "diabetes", "thyroid", "hypothyroid", "hyperthyroid", "acne", "pimple",
    "back pain", "chest pain", "stomach pain", "abdominal pain", "joint pain",
    "knee pain", "shoulder pain", "neck pain", "leg pain", "arm pain",
    "anxiety", "depression", "stress", "sleep", "insomnia",
    "blood pressure", "hypertension", "cholesterol", "heart", "cardiac",
    "kidney", "liver", "lung", "asthma", "allergy", "infection",
    "rash", "skin", "eczema", "psoriasis", "itching", "swelling",
    "nausea", "vomiting", "diarrhea", "constipation", "bloating", "gas",
    "weight", "obesity", "fatigue", "weakness", "dizziness", "vertigo",
    "migraine", "seizure", "epilepsy", "paralysis", "numbness", "tingling",
    "eye", "vision", "ear", "hearing", "nose", "throat", "sore throat",
    "pregnancy", "menstrual", "period", "pcod", "pcos", "fertility",
    "urinary", "urine", "uti", "kidney stone", "gallstone",
    "hair loss", "dandruff", "nail", "tooth", "gum", "dental",
    "cancer", "tumor", "cyst", "fibroid", "hernia", "appendix",
    "wound", "cut", "bruise", "fracture", "sprain", "muscle", "cramp",
    "erectile", "sexual", "std", "hiv", "hepatitis", "typhoid", "malaria",
    "dengue", "covid", "flu", "pneumonia", "bronchitis", "sinusitis",
    "vitamin", "iron", "anemia", "calcium", "protein", "nutrition",
    "memory", "alzheimer", "parkinson", "autism", "adhd",
    "swollen", "inflammation", "burning", "discharge", "bleeding",
}


def extract_keywords(text: str) -> set:
    """Extract medical keywords present in text."""
    text_lower = text.lower()
    found = set()
    for kw in MEDICAL_KEYWORDS:
        if kw in text_lower:
            found.add(kw)
    return found


def clean_text(text: str) -> str:
    """Normalize text for TF-IDF."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,?!'-]", "", text)
    return text


def clean_answer(text: str) -> str:
    """Clean doctor answer — remove artifacts."""
    text = re.sub(r"\bChat\s*Doctor\b\.?", "our medical AI", text, flags=re.IGNORECASE)
    text = re.sub(r"^Hi\s*doctor[,.]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^Hello\s*doctor[,.]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"-->$", "", text).strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text[0].upper() + text[1:] if text else text


def build_combined_text(row) -> str:
    """
    Combine Description + Patient question into one rich text field.
    Description often contains the disease name (e.g. 'Q. What causes mouth ulcers?')
    which is the most reliable signal for matching.
    """
    parts = []
    if pd.notna(row.get("description", "")) and str(row.get("description", "")).strip():
        # Description has highest weight — repeat it 3x
        desc = clean_text(str(row["description"]))
        parts.append(desc)
        parts.append(desc)
        parts.append(desc)
    if pd.notna(row.get("question", "")) and str(row.get("question", "")).strip():
        parts.append(clean_text(str(row["question"])))
    return " ".join(parts)


def load_model():
    """Load dataset and build (or restore from cache) the TF-IDF model."""
    global df, vectorizer_q, vectorizer_d, tfidf_matrix_q, tfidf_matrix_d

    log.info("Loading dataset from %s", DATASET_PATH)
    raw = pd.read_parquet(DATASET_PATH)
    log.info("Detected columns: %s", raw.columns.tolist())

    # ── Auto-detect columns ───────────────────────────────────────────────────
    has_description = "Description" in raw.columns

    if "Patient" in raw.columns and "Doctor" in raw.columns:
        if has_description:
            raw = raw[["Description", "Patient", "Doctor"]].copy()
            raw.columns = ["description", "question", "answer"]
        else:
            raw = raw[["Patient", "Doctor"]].copy()
            raw.columns = ["question", "answer"]
            raw["description"] = ""
        log.info("Using Patient/Doctor columns")

    elif "input" in raw.columns and "output" in raw.columns:
        raw = raw[["input", "output"]].copy()
        raw.columns = ["question", "answer"]
        raw["description"] = ""
        log.info("Using input/output columns")

    elif "question" in raw.columns and "answer" in raw.columns:
        if "description" not in raw.columns:
            raw["description"] = ""
        log.info("Using question/answer columns")

    else:
        raise ValueError(f"Unknown columns: {raw.columns.tolist()}")

    # ── Clean ─────────────────────────────────────────────────────────────────
    raw = raw.dropna(subset=["question", "answer"])
    raw["question_clean"] = raw["question"].apply(clean_text)
    raw["answer"]         = raw["answer"].apply(clean_answer)
    raw["combined"]       = raw.apply(build_combined_text, axis=1)
    raw = raw[raw["question_clean"].str.len() > 10].reset_index(drop=True)
    df = raw
    log.info("Dataset ready: %d rows", len(df))

    # ── Try cache ─────────────────────────────────────────────────────────────
    if os.path.exists(CACHE_PATH):
        log.info("Loading TF-IDF cache from %s", CACHE_PATH)
        with open(CACHE_PATH, "rb") as f:
            vectorizer_q, tfidf_matrix_q, vectorizer_d, tfidf_matrix_d = pickle.load(f)
        log.info("Cache loaded. Q-matrix: %s  D-matrix: %s",
                 tfidf_matrix_q.shape, tfidf_matrix_d.shape)
        return

    # ── Build vectorizers ─────────────────────────────────────────────────────
    log.info("Building TF-IDF models (~60s for 256K rows)...")

    # Vectorizer 1: on raw patient question
    vectorizer_q = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix_q = vectorizer_q.fit_transform(df["question_clean"])
    log.info("Q-matrix built: %s", tfidf_matrix_q.shape)

    # Vectorizer 2: on combined Description + Patient (richer signal)
    vectorizer_d = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix_d = vectorizer_d.fit_transform(df["combined"])
    log.info("D-matrix built: %s", tfidf_matrix_d.shape)

    # ── Save cache ────────────────────────────────────────────────────────────
    with open(CACHE_PATH, "wb") as f:
        pickle.dump((vectorizer_q, tfidf_matrix_q, vectorizer_d, tfidf_matrix_d), f)
    log.info("Cache saved to %s", CACHE_PATH)


def get_best_answer(user_question: str):
    """
    Multi-signal matching:
    1. TF-IDF similarity on patient questions  (weight 0.4)
    2. TF-IDF similarity on Description+question combined  (weight 0.6)
    3. Keyword overlap bonus  (up to +0.3)
    Pick the row with the highest combined score.
    """
    cleaned          = clean_text(user_question)
    user_keywords    = extract_keywords(user_question)

    # Signal 1 — question similarity
    q_vec  = vectorizer_q.transform([cleaned])
    sims_q = cosine_similarity(q_vec, tfidf_matrix_q).flatten()

    # Signal 2 — combined (description + question) similarity
    d_vec  = vectorizer_d.transform([cleaned])
    sims_d = cosine_similarity(d_vec, tfidf_matrix_d).flatten()

    # Weighted combination
    combined_score = (0.4 * sims_q) + (0.6 * sims_d)

    # Signal 3 — keyword overlap bonus
    if user_keywords:
        for idx in np.argsort(combined_score)[::-1][:50]:
            row_text = df.iloc[idx]["combined"] + " " + df.iloc[idx]["question_clean"]
            row_keywords = extract_keywords(row_text)
            overlap = len(user_keywords & row_keywords)
            if overlap > 0:
                # Bonus proportional to overlap ratio
                bonus = min(0.3, overlap * 0.15)
                combined_score[idx] += bonus

    top_indices = np.argsort(combined_score)[::-1][:TOP_K]
    best_idx    = top_indices[0]
    best_score  = float(combined_score[best_idx])

    if best_score < MIN_SCORE:
        return {
            "answer": (
                "I'm sorry, I couldn't find a confident answer for your query. "
                "Please describe your symptoms in more detail, or consult a "
                "qualified doctor for proper medical advice."
            ),
            "confidence":       round(best_score, 3),
            "matched_question": None,
            "status":           "low_confidence",
        }

    matched_q = df.iloc[best_idx]["question"][:120] + "…"

    return {
        "answer":           df.iloc[best_idx]["answer"],
        "confidence":       round(best_score, 3),
        "matched_question": matched_q,
        "status":           "ok",
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "status":    "Medical AI Backend is running",
        "rows":      len(df) if df is not None else 0,
        "endpoints": [
            "GET  /health",
            "POST /api/predict",
            "POST /api/predict/batch",
        ],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "rows":   len(df) if df is not None else 0,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    POST /api/predict
    Body:    { "question": "I have mouth ulcers since 3 days..." }
    Returns: { "answer": "...", "confidence": 0.72,
               "matched_question": "...", "status": "ok" }
    """
    body = request.get_json(silent=True)

    if not body or "question" not in body:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    question = str(body["question"]).strip()

    if len(question) < 5:
        return jsonify({
            "error": "Please describe your symptoms in more detail."
        }), 400

    if len(question) > 2000:
        return jsonify({
            "error": "Question is too long. Please limit to 2000 characters."
        }), 400

    result = get_best_answer(question)
    return jsonify(result)


@app.route("/api/predict/batch", methods=["POST"])
def predict_batch():
    """
    POST /api/predict/batch
    Body:    { "questions": ["...", "..."] }
    Returns: { "results": [...] }
    """
    body = request.get_json(silent=True)

    if not body or "questions" not in body:
        return jsonify({"error": "Missing 'questions' list"}), 400

    questions = body["questions"]

    if not isinstance(questions, list) or len(questions) > 10:
        return jsonify({
            "error": "'questions' must be a list of up to 10 items"
        }), 400

    results = [get_best_answer(q) for q in questions if isinstance(q, str)]
    return jsonify({"results": results})


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=False)

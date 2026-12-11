"""Interface de démonstration pour le projet d'analyse de sentiments."""

from __future__ import annotations

import json
import hashlib
import html
import re
import unicodedata
from io import BytesIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    DetectorFactory.seed = 0
except ImportError:
    LangDetectException = Exception
    detect_langs = None

try:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
except ImportError:
    torch = None
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
SCORE_COLORMAP = LinearSegmentedColormap.from_list(
    "sentiment_scores", ["#FEE2E2", "#FEF3C7", "#DCFCE7"]
)
MODEL_CANDIDATES = (
    MODELS_DIR / "linear_svc_imdb.pkl",
    MODELS_DIR / "sentiment_pipeline.joblib",
)
REVIEW_EXAMPLES = {
    "positive": [
        "A wonderful film with a moving story and excellent performances.",
        "A moving story, confident direction, and excellent performances made this one of my favorite films.",
        "Beautifully shot and wonderfully acted, this film kept me engaged from beginning to end.",
    ],
    "negative": [
        "A dull and confusing movie with poor acting. I would not recommend it.",
        "The plot is predictable, the dialogue feels flat, and the pacing makes the film difficult to finish.",
        "I found the characters unconvincing and the ending rushed. This was a disappointing watch.",
    ],
    "mixed": [
        "The acting is excellent, but the story is slow and the ending is disappointing.",
        "The lead performance is compelling, although the script is uneven and the final act feels rushed.",
        "It has striking visuals and a memorable soundtrack, but the slow pacing weakens the story.",
    ],
}

st.set_page_config(
    page_title="Analyse de sentiments | Projet 05",
    page_icon="🎬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .st-key-hero {
        overflow: hidden;
        background: linear-gradient(110deg, #ffffff 0%, #e2e8f0 100%);
        border: 1px solid #d9e1ea;
        border-left: 5px solid #0f2137;
        border-radius: 10px;
        padding: 0.8rem 1.35rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 12px rgba(15, 33, 55, 0.04);
    }
    .st-key-hero h1, .st-key-hero h2, .st-key-hero h3, .st-key-hero h4 {
        color: #0f2137;
        letter-spacing: -0.025em;
    }
    .st-key-hero h1 { font-size: 2.25rem; font-weight: 750; }
    .st-key-sidebar_brand h2 {
        color: #a9c7d8;
        margin-bottom: 0.18rem;
        font-size: 1.3rem;
        font-weight: 750;
        letter-spacing: -0.025em;
    }
    .st-key-sidebar_brand p {
        color: #d5dee8;
        font-size: 0.9rem;
    }
    .st-key-model_upload {
        padding: 0.45rem;
        border: 1px solid #526276;
        border-radius: 9px;
        background: #142941;
    }
    .st-key-model_upload label { color: #edf3f8; }
    .model-status {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.65rem 0.8rem;
        margin-top: 0.65rem;
        color: #ffffff;
        background: #2b5b84;
        border: 1px solid #426d92;
        border-radius: 9px;
        font-size: 0.9rem;
    }
    .model-status-dot {
        width: 0.5rem;
        height: 0.5rem;
        flex: 0 0 0.5rem;
        border-radius: 50%;
        background: #b9d7c4;
    }
    .model-status small { color: #dbe7f1; overflow-wrap: anywhere; }
    .st-key-review_form {
        padding: 1.25rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .st-key-review_text textarea {
        border-color: #cbd5e1;
        border-radius: 7px;
    }
    .st-key-review_text textarea:focus {
        border-color: #25637a;
        box-shadow: 0 0 0 3px rgba(37, 99, 122, 0.13);
    }
    .st-key-analyze_submit button {
        padding: 0.45rem 1rem;
        border: 1px solid #25637a;
        border-radius: 6px;
        background: #25637a;
        color: #ffffff;
        font-weight: 650;
        transition: background-color 150ms ease, box-shadow 150ms ease;
    }
    .st-key-analyze_submit button:hover {
        background: #1e5368;
        box-shadow: 0 3px 9px rgba(15, 33, 55, 0.14);
    }
    .st-key-example_card_positive,
    .st-key-example_card_negative,
    .st-key-example_card_mixed {
        padding: 0.3rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 9px;
        box-shadow: 0 2px 7px rgba(15, 23, 42, 0.035);
    }
    .st-key-example_positive button,
    .st-key-example_negative button,
    .st-key-example_mixed button {
        position: relative;
        padding-right: 1.8rem;
        border: 0;
        background: #ffffff;
        color: #26374b;
        text-align: left;
    }
    .st-key-example_positive button::after,
    .st-key-example_negative button::after,
    .st-key-example_mixed button::after {
        content: "";
        position: absolute;
        top: 50%;
        right: 0.65rem;
        width: 0.45rem;
        height: 0.45rem;
        border-radius: 50%;
        transform: translateY(-50%);
    }
    .st-key-example_positive button::after { background: #b8dfc4; }
    .st-key-example_negative button::after { background: #efc1c5; }
    .st-key-example_mixed button::after { background: #f1d9a8; }
    .st-key-example_positive button:hover,
    .st-key-example_negative button:hover,
    .st-key-example_mixed button:hover {
        background: #f8fafc;
        border: 0;
    }
    .st-key-linguistic_case_negation,
    .st-key-linguistic_case_mixed {
        padding-left: 0.45rem;
        border-left: 3px solid #d97706;
        border-radius: 8px;
        background: #fffbeb;
    }
    .st-key-linguistic_case_irony {
        padding-left: 0.45rem;
        border-left: 3px solid #8b5cf6;
        border-radius: 8px;
        background: #f5f3ff;
    }
    .st-key-linguistic_case_oov {
        padding-left: 0.45rem;
        border-left: 3px solid #3b82f6;
        border-radius: 8px;
        background: #eff6ff;
    }
    .st-key-linguistic_case_domain {
        padding-left: 0.45rem;
        border-left: 3px solid #0f766e;
        border-radius: 8px;
        background: #f0fdfa;
    }
    @media (max-width: 640px) {
        .st-key-hero h1 { font-size: 1.9rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def clean_text(text: str) -> str:
    """Reproduit le nettoyage IMDB du notebook en conservant Unicode et négations."""
    text = unicodedata.normalize("NFC", str(text))
    text = html.unescape(text)
    text = re.sub(r"<.*?>", " ", text)
    # Python's Unicode-aware \w conserve lettres accentuées et alphabet arabe.
    text = re.sub(r"[^\w\s'\u064b-\u065f\u0670\u06d6-\u06ed]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().lower()


LANGUAGE_NAMES = {
    "ar": "arabe", "en": "anglais", "fr": "français",
}

TRANSLATION_MODELS = {
    "fr": "Helsinki-NLP/opus-mt-fr-en",
    "ar": "Helsinki-NLP/opus-mt-ar-en",
}


def detect_review_language(text: str) -> tuple[str, float] | None:
    """Détecte les trois langues prises en charge, y compris les avis courts en arabe."""
    text = unicodedata.normalize("NFC", str(text)).strip()
    if not text:
        return None
    if re.search(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", text):
        return "arabe", 1.0
    if detect_langs is not None:
        try:
            guesses = detect_langs(text)
        except LangDetectException:
            guesses = []
        if guesses:
            best = guesses[0]
            if best.prob >= 0.50 and best.lang in LANGUAGE_NAMES:
                return LANGUAGE_NAMES[best.lang], float(best.prob)

    # Secours léger pour les environnements où langdetect n'est pas encore installé.
    words = set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))
    french = {"ce", "cet", "cette", "est", "suis", "très", "et", "je", "un", "une", "le", "la", "les", "des", "pas", "mauvais", "excellent", "satisfait", "ennuyeux", "produit", "film"}
    english = {"this", "that", "the", "is", "are", "am", "i", "very", "and", "a", "an", "not", "bad", "good", "movie", "product", "excellent", "terrible", "amazing", "disappointing"}
    fr_score, en_score = len(words & french), len(words & english)
    if fr_score >= 2 and fr_score > en_score:
        return "français", min(0.95, 0.55 + fr_score * 0.05)
    if en_score >= 2 and en_score > fr_score:
        return "anglais", min(0.95, 0.55 + en_score * 0.05)
    return None


@st.cache_resource
def load_translation_model(language_code: str):
    """Charge en mémoire le modèle MarianMT de traduction indiqué dans le notebook."""
    if torch is None or AutoTokenizer is None or AutoModelForSeq2SeqLM is None:
        raise RuntimeError(
            "La traduction locale nécessite torch, transformers et sentencepiece. "
            "Installez les dépendances listées dans requirements.txt."
        )
    model_name = TRANSLATION_MODELS[language_code]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    translator = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    translator.eval()
    return tokenizer, translator


def translate_to_english(text: str, language_code: str) -> str:
    """Traduit le français ou l'arabe localement et refuse une sortie vide."""
    if language_code == "en":
        return text.strip()
    try:
        tokenizer, translator = load_translation_model(language_code)
        inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            generated = translator.generate(**inputs, max_new_tokens=512, num_beams=4)
        translated = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
    except Exception as exc:
        raise RuntimeError(f"La traduction vers l’anglais a échoué : {exc}") from exc
    if not translated or not re.search(r"[A-Za-z]", translated):
        raise RuntimeError("La traduction n’a pas produit de texte anglais exploitable.")
    return translated


def prepare_review_for_model(text: str) -> tuple[str, str, str, float]:
    """Retourne langue, nom, anglais et texte préparé selon le notebook IMDB."""
    detected = detect_review_language(text)
    if detected is None:
        raise ValueError("Langue non reconnue. Saisissez un commentaire en français, en arabe ou en anglais.")
    language_name, language_score = detected
    language_code = next(code for code, name in LANGUAGE_NAMES.items() if name == language_name)
    english_text = translate_to_english(text, language_code)
    cleaned = clean_text(english_text)
    if not cleaned:
        raise ValueError("Le texte ne contient aucun mot exploitable après nettoyage.")
    return language_code, language_name, english_text, language_score


def load_next_review_example(sentiment: str) -> None:
    """Charge l’exemple suivant de la catégorie, avant le rerun Streamlit."""
    examples = REVIEW_EXAMPLES[sentiment]
    index_key = f"review_example_index_{sentiment}"
    next_index = (st.session_state.get(index_key, -1) + 1) % len(examples)
    st.session_state[index_key] = next_index
    st.session_state["review_text"] = examples[next_index]


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_resource
def load_uploaded_model(model_bytes: bytes):
    return joblib.load(BytesIO(model_bytes))


@st.cache_data
def load_metrics() -> dict:
    if METRICS_PATH.exists():
        try:
            with METRICS_PATH.open(encoding="utf-8") as file:
                data = json.load(file)
                return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def class_index(classes, positive: bool) -> int:
    """Index de la classe positive ou négative dans classes_."""
    for index, value in enumerate(classes):
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"positive", "pos", "1", "true"} or "posit" in normalized:
                is_positive = True
            elif normalized in {"negative", "neg", "0", "false"} or "négat" in normalized or "negat" in normalized:
                is_positive = False
            else:
                continue
        else:
            try:
                is_positive = int(value) == 1
            except (TypeError, ValueError):
                continue
        if is_positive == positive:
            return index
    return 1 if positive else 0


def score_review(model, text: str) -> tuple[int, float, str]:
    """Retourne la classe prédite, son score orienté et la nature du score."""
    classes = list(getattr(model, "classes_", [0, 1]))
    positive_index = class_index(classes, positive=True)
    prediction = model.predict([text])[0]
    positive_label = classes[positive_index]
    is_positive = prediction == positive_label

    if hasattr(model, "predict_proba"):
        positive_score = float(model.predict_proba([text])[0][positive_index])
        score_name = "Probabilité calculée par le modèle"
    elif hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function([text])).reshape(-1)
        raw_score = float(decision[0])
        # La sortie de LinearSVC est un score de marge, pas une probabilité.
        if len(classes) == 2 and positive_index == 0:
            raw_score = -raw_score
        positive_score = float(1 / (1 + np.exp(-np.clip(raw_score, -30, 30))))
        score_name = "Indice de décision indicatif (non calibré)"
    else:
        positive_score = 1.0 if is_positive else 0.0
        score_name = "Classe prédite (score non disponible)"

    predicted_score = positive_score if is_positive else 1.0 - positive_score
    return int(is_positive), predicted_score, score_name


def normalize_sentiment(value) -> int:
    """Convertit une étiquette binaire courante vers 0 (négatif) ou 1 (positif)."""
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return int(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "positive", "positif", "pos", "true"}:
        return 1
    if normalized in {"0", "negative", "negatif", "négatif", "neg", "false"}:
        return 0
    raise ValueError(f"Étiquette non reconnue : {value!r}. Utilisez positif/négatif ou 1/0.")


def evaluate_labeled_reviews(model, dataframe: pd.DataFrame, text_column: str, label_column: str) -> dict:
    """Évalue le pipeline actif et retourne métriques et erreurs vérifiées par étiquette."""
    rows = dataframe[[text_column, label_column]].dropna().copy()
    rows[text_column] = rows[text_column].astype(str).str.strip()
    rows = rows[rows[text_column] != ""]
    if rows.empty:
        raise ValueError("Le fichier ne contient aucun avis étiqueté exploitable.")

    y_true, cleaned, raw_texts = [], [], []
    for raw_text, label in zip(rows[text_column], rows[label_column]):
        try:
            _, _, english_text, _ = prepare_review_for_model(raw_text)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"Avis non traité ({raw_text[:80]!r}) : {exc}") from exc
        y_true.append(normalize_sentiment(label))
        cleaned.append(clean_text(english_text))
        raw_texts.append(raw_text)

    raw_predictions = model.predict(cleaned)
    y_pred = [normalize_sentiment(value) for value in raw_predictions]
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Négatif", "Positif"],
        output_dict=True,
        zero_division=0,
    )
    errors = [
        {"Avis": text, "Vrai sentiment": "Positif" if truth else "Négatif",
         "Prédiction": "Positif" if prediction else "Négatif"}
        for text, truth, prediction in zip(raw_texts, y_true, y_pred)
        if truth != prediction
    ]
    return {
        "count": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "report": report,
        "errors": errors,
    }


def analyze_review_batch(model, dataframe: pd.DataFrame, text_column: str) -> pd.DataFrame:
    """Prédit les avis du CSV et n’appelle un score de confiance que s’il est calibré."""
    result = dataframe.copy()
    result[text_column] = result[text_column].fillna("").astype(str).str.strip()
    valid = result[text_column].ne("")
    prepared_rows = []
    for index in result.index[valid]:
        try:
            language_code, language_name, english_text, _ = prepare_review_for_model(result.at[index, text_column])
            prepared_rows.append((index, language_code, language_name, english_text, clean_text(english_text)))
        except (ValueError, RuntimeError) as exc:
            prepared_rows.append((index, "", "", "", ""))
            result.at[index, "Erreur d'analyse"] = str(exc)
    usable = [row for row in prepared_rows if row[4]]
    if not usable:
        raise ValueError("Aucun avis exploitable n’a été trouvé dans la colonne choisie.")

    predictions = model.predict([row[4] for row in usable])
    result["Sentiment prédit"] = ""
    result["Langue détectée"] = ""
    result["Traduction anglaise"] = ""
    for row, prediction in zip(usable, predictions):
        index, language_code, language_name, english_text, _ = row
        result.at[index, "Sentiment prédit"] = str(prediction)
        result.at[index, "Langue détectée"] = language_name
        if language_code != "en":
            result.at[index, "Traduction anglaise"] = english_text

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba([row[4] for row in usable]))
        result["Confiance (probabilité)"] = np.nan
        for row, probability in zip(usable, probabilities.max(axis=1)):
            result.at[row[0], "Confiance (probabilité)"] = probability
    elif hasattr(model, "decision_function"):
        margins = np.asarray(model.decision_function([row[4] for row in usable])).reshape(-1)
        result["Marge de décision (non calibrée)"] = np.nan
        for row, margin in zip(usable, margins):
            result.at[row[0], "Marge de décision (non calibrée)"] = margin

    return result


def show_batch_analysis(model, model_name: str | None) -> None:
    st.subheader("Analyse de plusieurs avis (CSV)")
    st.caption(
        "Importez un CSV contenant une colonne d’avis. Les prédictions sont ajoutées au fichier téléchargeable. "
        "Un score de confiance n’est affiché que si le modèle fournit des probabilités."
    )
    uploaded = st.file_uploader("Fichier CSV d’avis", type=["csv"], key="batch_reviews_csv")
    if not uploaded:
        return
    try:
        try:
            dataframe = pd.read_csv(uploaded, encoding="utf-8-sig")
        except UnicodeDecodeError:
            uploaded.seek(0)
            dataframe = pd.read_csv(uploaded, encoding="latin-1")
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Impossible de lire ce CSV : {exc}")
        return
    if dataframe.empty or not len(dataframe.columns):
        st.error("Le CSV ne contient aucune colonne exploitable.")
        return

    columns = list(dataframe.columns)
    preferred = next(
        (column for column in columns if str(column).strip().lower() in {"avis", "text", "review", "texte"}),
        columns[0],
    )
    text_column = st.selectbox(
        "Colonne contenant les avis", columns, index=columns.index(preferred), key="batch_text_column"
    )
    digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
    result_key = f"batch_result:{digest}:{text_column}:{model_name}:{id(model)}"
    if st.button("Analyser le CSV", type="primary", key="run_batch_analysis"):
        if model is None:
            st.error("Aucun modèle n’est actuellement chargé.")
        else:
            try:
                st.session_state[result_key] = analyze_review_batch(model, dataframe, text_column)
            except (ValueError, KeyError, TypeError) as exc:
                st.error(f"Analyse impossible : {exc}")
            except Exception as exc:
                st.error(f"Le modèle n’a pas pu traiter ce fichier : {exc}")

    result = st.session_state.get(result_key)
    if result is None:
        return
    label_counts = result["Sentiment prédit"].replace("", np.nan).value_counts()
    st.caption(f"Modèle : {model_name or 'actif'} · {int(label_counts.sum()):,} avis analysés")
    counts = st.columns(max(1, len(label_counts)))
    for column, (label, count) in zip(counts, label_counts.items()):
        column.metric(str(label), f"{int(count):,}")
    st.dataframe(result, hide_index=True, width="stretch", alt="Avis du CSV annotés avec le sentiment prédit et, si disponible, une probabilité de confiance.")
    st.download_button(
        "Télécharger les résultats CSV",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name="avis_analyses.csv",
        mime="text/csv",
        key="download_batch_results",
    )


def style_score_table(dataframe: pd.DataFrame, score_columns: list[str]):
    """Applique une échelle rouge–ambre–vert aux colonnes de scores."""
    columns = [column for column in score_columns if column in dataframe.columns]
    styler = dataframe.style.set_properties(**{"color": "#0F172A"})
    if columns:
        styler = styler.background_gradient(
            cmap=SCORE_COLORMAP,
            subset=columns,
            vmin=0,
            vmax=1,
            axis=None,
        )
    return styler


def score_as_fraction(value):
    try:
        text = str(value).strip()
        number = float(text.rstrip("%"))
        return number / 100 if text.endswith("%") or number > 1 else number
    except (TypeError, ValueError):
        return np.nan


def show_uploaded_test_evaluation(model, model_name: str | None) -> None:
    st.subheader("Évaluer le modèle sur vos avis étiquetés")
    st.caption(
        "Importez un CSV avec une colonne de texte et une colonne contenant le vrai sentiment. "
        "Étiquettes acceptées : positif/négatif ou 1/0. L’évaluation est plus pertinente sur des avis anglais du même domaine que le modèle IMDb."
    )
    uploaded = st.file_uploader(
        "Fichier CSV de test",
        type=["csv"],
        help="Exemple de colonnes acceptées : avis,categorie_attendue ou text,label.",
        key="labeled_test_csv",
    )
    if not uploaded:
        return

    try:
        try:
            dataframe = pd.read_csv(uploaded, encoding="utf-8-sig")
        except UnicodeDecodeError:
            uploaded.seek(0)
            dataframe = pd.read_csv(uploaded, encoding="latin-1")
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Impossible de lire ce CSV : {exc}")
        return

    if dataframe.empty or len(dataframe.columns) < 2:
        st.error("Le CSV doit contenir au moins une colonne d’avis et une colonne de sentiment réel.")
        return

    columns = list(dataframe.columns)
    text_defaults = [column for column in columns if str(column).strip().lower() in {"avis", "text", "review", "texte"}]
    label_defaults = [column for column in columns if str(column).strip().lower() in {"categorie_attendue", "label", "sentiment", "target", "polarite"}]
    text_default = text_defaults[0] if text_defaults else columns[0]
    label_default = next((column for column in label_defaults if column != text_default), next(column for column in columns if column != text_default))

    control_left, control_right = st.columns(2)
    with control_left:
        text_column = st.selectbox("Colonne des avis", columns, index=columns.index(text_default), key="test_text_column")
    label_options = [column for column in columns if column != text_column]
    with control_right:
        label_default = label_default if label_default in label_options else label_options[0]
        label_column = st.selectbox("Colonne du sentiment réel", label_options, index=label_options.index(label_default), key="test_label_column")

    file_digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
    result_key = f"labeled_eval:{file_digest}:{text_column}:{label_column}:{model_name}:{id(model)}"
    if st.button("Évaluer les prédictions", type="primary", key="run_labeled_evaluation"):
        if model is None:
            st.error("Aucun modèle n’est actuellement chargé.")
        else:
            try:
                st.session_state[result_key] = evaluate_labeled_reviews(
                    model, dataframe, text_column, label_column
                )
            except (ValueError, KeyError, TypeError) as exc:
                st.error(f"Évaluation impossible : {exc}")
            except Exception as exc:
                st.error(f"Le modèle n’a pas pu traiter ce fichier : {exc}")

    result = st.session_state.get(result_key)
    if result is None:
        return

    st.caption(f"Évaluation du modèle **{model_name or 'actif'}** sur {result['count']:,} avis étiquetés.")
    metric_columns = st.columns(4)
    for column, label, value in zip(
        metric_columns,
        ("Accuracy", "Précision", "Rappel", "F1-score"),
        (result["accuracy"], result["precision"], result["recall"], result["f1"]),
    ):
        column.metric(label, f"{value:.1%}")

    error_count = len(result["errors"])
    if error_count:
        st.warning(f"{error_count} erreur(s) trouvée(s) dans ce fichier. Voici les cinq premières :")
        st.dataframe(
            pd.DataFrame(result["errors"][:5]),
            hide_index=True,
            width="stretch",
            alt="Jusqu’à cinq avis dont la prédiction diffère du sentiment réel indiqué dans le CSV.",
        )
    else:
        st.success("Aucune erreur trouvée : toutes les prédictions correspondent aux étiquettes fournies.")

    with st.expander("Voir le rapport de classification de ce fichier"):
        class_rows = []
        for class_name in ("Négatif", "Positif"):
            values = result["report"][class_name]
            class_rows.append({
                "Classe": class_name,
                "Précision": values["precision"],
                "Rappel": values["recall"],
                "F1": values["f1-score"],
                "Avis évalués": int(values["support"]),
            })
        class_frame = pd.DataFrame(class_rows)
        st.dataframe(
            style_score_table(class_frame, ["Précision", "Rappel", "F1"]),
            hide_index=True,
            width="stretch",
            alt="Précision, rappel, F1 et nombre d’avis évalués pour chaque sentiment du CSV.",
        )

    matrix = np.asarray(result["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(4.8, 3.4))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Négatif", "Positif"])
    axis.set_yticks([0, 1], labels=["Négatif", "Positif"])
    axis.set_xlabel("Prédit")
    axis.set_ylabel("Réel")
    axis.set_title("Matrice de confusion — fichier importé")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, f"{value:,}", ha="center", va="center", color="#14263d")
    st.pyplot(figure, alt="Matrice de confusion des prédictions évaluées contre les sentiments réels du CSV.")
    plt.close(figure)


def show_evaluation(metrics: dict, model=None, model_name: str | None = None) -> None:
    st.title("Évaluation des modèles")
    show_batch_analysis(model, model_name)
    st.divider()
    show_uploaded_test_evaluation(model, model_name)
    st.divider()
    st.write(
        "Comparaison des classifieurs sur les métriques enregistrées dans le projet. "
        "Les valeurs correspondent au fichier local `models/evaluation_metrics.json`."
    )

    model_labels = [
        ("baseline_dummy", "Baseline · Dummy"),
        ("logistic_regression", "TF-IDF · régression logistique"),
        ("naive_bayes", "TF-IDF · Naive Bayes"),
        ("linear_svc", "TF-IDF · LinearSVC"),
    ]
    available = [(key, label, metrics[key]) for key, label in model_labels if key in metrics]
    if not available:
        st.info("Aucun résultat d’évaluation enregistré. Consultez le notebook pour les expériences.")
        return

    rows = []
    for _, label, result in available:
        rows.append({
            "Modèle": label,
            "Accuracy": result.get("accuracy", 0),
            "Précision": result.get("precision", 0),
            "Rappel": result.get("recall", 0),
            "F1": result.get("f1", 0),
        })
    comparison_frame = pd.DataFrame(rows)
    st.subheader("Comparaison visuelle des métriques")
    chart_rows = []
    for _, label, result in available:
        for metric_name, metric_key in (
            ("Accuracy", "accuracy"),
            ("Précision", "precision"),
            ("Rappel", "recall"),
            ("F1-score", "f1"),
        ):
            chart_rows.append({
                "Métrique": metric_name,
                "Modèle": label,
                "Score": float(result.get(metric_key, 0)),
            })
    st.bar_chart(
        pd.DataFrame(chart_rows),
        x="Métrique",
        y="Score",
        color="Modèle",
        stack=False,
        sort=False,
        height=360,
        alt="Comparaison côte à côte des scores Accuracy, précision, rappel et F1 de chaque modèle.",
    )
    st.subheader("Valeurs exactes")
    st.dataframe(
        style_score_table(comparison_frame, ["Accuracy", "Précision", "Rappel", "F1"])
        .format({"Accuracy": "{:.1%}", "Précision": "{:.1%}", "Rappel": "{:.1%}", "F1": "{:.1%}"}),
        hide_index=True,
        width="stretch",
        alt="Comparaison des métriques d’évaluation des classifieurs du projet.",
    )
    st.caption("Les teintes résument les scores : rouge plus faible, ambre intermédiaire, vert plus élevé. Les valeurs restent affichées.")

    best = max(available, key=lambda item: item[2].get("f1", 0))
    if len(available) > 1:
        st.success(f"Meilleur F1 enregistré : **{best[1]}** ({best[2].get('f1', 0):.1%}).")

    chosen_key = st.selectbox(
        "Inspecter la matrice de confusion",
        options=[key for key, _, _ in available],
        format_func=lambda key: next(label for item_key, label, _ in available if item_key == key),
    )
    selected = metrics[chosen_key]
    matrix = selected.get("confusion_matrix")
    if matrix and len(matrix) == 2:
        cm = np.asarray(matrix)
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Négatif", "Positif"])
        ax.set_yticks([0, 1], labels=["Négatif", "Positif"])
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title("Matrice de confusion")
        for (row, col), value in np.ndenumerate(cm):
            ax.text(col, row, f"{value:,}", ha="center", va="center", color="#14263d")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig, alt="Matrice comparant les classes réelles et prédites pour le modèle choisi.")
        plt.close(fig)

    report = selected.get("report", {})
    class_rows = []
    for class_name in ("Négatif", "Positif", "negative", "positive"):
        if class_name in report:
            values = report[class_name]
            class_rows.append({
                "Classe": class_name.capitalize(),
                "Précision": values.get("precision", 0),
                "Rappel": values.get("recall", 0),
                "F1": values.get("f1-score", values.get("f1", 0)),
                "Avis évalués": values.get("support", 0),
            })
    if class_rows:
        st.subheader("Résultats par classe")
        class_frame = pd.DataFrame(class_rows)
        st.dataframe(
            style_score_table(class_frame, ["Précision", "Rappel", "F1"]),
            hide_index=True,
            width="stretch",
            alt="Précision, rappel, F1 et effectif évalué pour chacune des classes.",
        )

    st.subheader("Cinq cas linguistiques à surveiller")
    st.caption(
        "Exemples de limites typiques d’un classifieur TF-IDF ; ils ne sont pas présentés "
        "comme des erreurs mesurées sur le jeu de test du projet."
    )
    failure_cases = [
        ("negation", "Négation", "This film is not bad.", "Le mot ‘bad’ peut peser négativement ; les bigrammes aident, sans résoudre toutes les négations."),
        ("irony", "Ironie", "Great movie — I fell asleep in five minutes.", "Les mots positifs peuvent masquer le sens ironique et le contraste."),
        ("oov", "Mots rares ou fautes", "An amazng, unforgetable film.", "Une faute ou un terme rare peut ne pas exister dans le vocabulaire TF-IDF."),
        ("mixed", "Avis mixte", "Beautiful visuals, but a painfully slow story.", "Les signaux opposés peuvent se compenser ; le modèle ne propose pas de classe neutre."),
        ("domain", "Changement de domaine", "A terrifying villain makes this horror film brilliant.", "Le poids d’un mot dépend du corpus et du domaine dans lesquels le modèle l’a appris."),
    ]
    for case_key, title, example, explanation in failure_cases:
        with st.container(key=f"linguistic_case_{case_key}"):
            with st.expander(title):
                st.markdown(f"**Exemple :** *{example}*")
                st.write(explanation)

    study = metrics.get("hyperparameter_study", [])
    if study:
        st.subheader("Réglages comparés")
        normalized = []
        for item in study:
            normalized.append({
                "Réglage": item.get("Réglage", item.get("param", "")),
                "F1 validation": score_as_fraction(item.get("F1 (val)", item.get("f1_val", ""))),
                "Commentaire": item.get("Explication", item.get("description", "")),
            })
        study_frame = pd.DataFrame(normalized)
        st.dataframe(
            style_score_table(study_frame, ["F1 validation"]).format(
                {"F1 validation": lambda value: f"{value:.1%}" if pd.notna(value) else "—"}
            ),
            hide_index=True,
            width="stretch",
            alt="Réglages TF-IDF comparés sur le jeu de validation et leurs scores F1.",
        )

    st.caption(
        "Les scores sont ceux déjà consignés dans le projet. Le corpus source et le protocole complet "
        "ne sont pas présents dans ce dossier ; ces résultats ne sont donc pas recalculés ici."
    )


def show_method() -> None:
    st.title("Méthode et limites")
    st.write("La tâche est une classification supervisée : le modèle apprend à partir d’avis déjà étiquetés.")
    frame_left, frame_right = st.columns(2)
    with frame_left:
        with st.container(border=True):
            st.subheader("Cadre du projet")
            st.markdown(
                "- **Texte :** critiques de films.\n"
                "- **Langue du modèle :** anglais ; les commentaires français et arabes sont traduits avant prédiction.\n"
                "- **Classes :** négatif et positif.\n"
                "- **Usage :** démonstration et exploration de la polarité d’avis."
            )
    with frame_right:
        with st.container(border=True):
            st.subheader("Modèles comparés")
            st.markdown(
                "- **Baseline :** DummyClassifier.\n"
                "- **Classifieurs :** régression logistique, MultinomialNB et LinearSVC.\n"
                "- **Représentation :** TF-IDF avec mots et groupes de mots."
            )

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Comment lire la prédiction")
            st.markdown(
                "Les avis français ou arabes sont traduits en anglais, puis préparés selon le notebook et "
                "transformés par le vectoriseur TF-IDF du pipeline sauvegardé. "
                "Le classifieur attribue une classe. Pour LinearSVC, le score affiché est indicatif et "
                "n’est pas une probabilité calibrée."
            )
    with right:
        with st.container(border=True):
            st.subheader("Ce qu’il ne sait pas bien faire")
            st.markdown(
                "- Comprendre sûrement l’ironie ou le sarcasme.\n"
                "- Interpréter toutes les négations éloignées ou complexes.\n"
                "- Reconnaître les fautes et les mots absents de son vocabulaire.\n"
                "- Éviter les pertes de nuance dues à la traduction des avis français ou arabes.\n"
                "- Transférer ses apprentissages au-delà des critiques de films IMDB.\n"
                "- Exprimer une classe neutre : un avis mixte est forcé dans une des deux classes."
            )
    st.info(
        "Le modèle porte le nom `linear_svc_imdb.pkl`, mais le corpus brut et sa fiche documentaire ne sont pas inclus. "
        "Complétez dans le rapport la source exacte, la licence, le nombre d’avis et leur répartition avant de présenter "
        "ces détails comme vérifiés."
    )
    st.caption("Une prédiction est une aide à l’analyse, pas une vérité certaine. Les avis ambigus méritent une lecture humaine.")


# Le modèle importé est chargé en mémoire pour la session ; il ne remplace pas le fichier du projet.
model_path = next((path for path in MODEL_CANDIDATES if path.exists()), None)
with st.sidebar:
    with st.container(key="sidebar_brand"):
        st.markdown("## Projet 05 · NLP")
        st.caption("Analyse des sentiments · Binôme 5")
    st.markdown("---")
    uploaded_model = st.file_uploader(
        "Charger un autre modèle",
        type=["pkl", "joblib"],
        help="Importez un pipeline scikit-learn déjà entraîné, idéalement TF-IDF + classifieur dans un seul fichier.",
        key="model_upload",
    )
    if uploaded_model:
        st.caption(f"Modèle de session : {uploaded_model.name}")
    elif model_path:
        st.caption(f"Modèle par défaut : {model_path.name}")
    else:
        st.warning("Aucun modèle par défaut dans `models/`.")

model = None
model_error = None
active_model_name = uploaded_model.name if uploaded_model else (model_path.name if model_path else None)
try:
    if uploaded_model:
        model = load_uploaded_model(uploaded_model.getvalue())
        if not hasattr(model, "named_steps"):
            raise ValueError(
                "Importez le pipeline complet (vectoriseur TF-IDF + classifieur), pas le classifieur seul."
            )
    elif model_path:
        model = load_model(str(model_path))
except Exception as exc:  # Erreur de format, de classe Python ou de version scikit-learn.
    model_error = str(exc)

with st.sidebar:
    if model is not None:
        safe_model_name = html.escape(active_model_name or "modèle chargé")
        st.markdown(
            f'<div class="model-status" role="status">'
            f'<span class="model-status-dot" aria-hidden="true"></span>'
            f'<span><strong>Modèle prêt</strong><br><small>{safe_model_name}</small></span></div>',
            unsafe_allow_html=True,
        )
    elif model_error:
        st.error("Le modèle n’a pas pu être chargé.")
        st.caption(model_error)

with st.container(key="hero"):
    st.title("Analyse des sentiments")

tab_predict, tab_eval, tab_about = st.tabs([
    "Analyser un avis",
    "Évaluation",
    "À propos",
])

with tab_predict:
    with st.form("review_form", border=True):
        review = st.text_area(
            "Avis à analyser",
            key="review_text",
            height=150,
            placeholder="Écrivez un commentaire en français, en arabe ou en anglais…",
            help="La langue est détectée automatiquement ; le français et l’arabe sont traduits en anglais pour le modèle IMDB.",
        )
        submitted = st.form_submit_button(
            "Analyser l’avis",
            type="primary",
            icon=":material/search:",
            key="analyze_submit",
        )

    st.subheader("Testez rapidement")
    st.caption("Chaque clic charge un nouvel exemple en anglais de cette catégorie.")
    example_buttons = [
        ("Avis positif", "positive"),
        ("Avis négatif", "negative"),
        ("Avis mitigé", "mixed"),
    ]
    example_columns = st.columns(3, gap="small")
    for column, (label, sentiment_key) in zip(example_columns, example_buttons):
        card_key = f"example_card_{sentiment_key}"
        button_key = f"example_{sentiment_key}"
        with column:
            with st.container(key=card_key):
                st.button(
                    label,
                    key=button_key,
                    width="stretch",
                    on_click=load_next_review_example,
                    args=(sentiment_key,),
                )

    if submitted:
        if not review.strip():
            st.warning("Saisissez un avis avant de lancer l’analyse.")
        elif model is None:
            st.error("L’analyse est indisponible : aucun modèle n’a pu être chargé.")
        else:
            language = detect_review_language(review)
            if language is None:
                st.error("Langue non reconnue. Saisissez un commentaire en français, en arabe ou en anglais.")
            else:
                language_name, language_score = language
                language_code = next(code for code, name in LANGUAGE_NAMES.items() if name == language_name)
                st.caption(f"Langue détectée : **{language_name}** · estimation {language_score:.0%}")
                st.markdown("**Commentaire original**")
                st.write(review)
                try:
                    english_text = translate_to_english(review, language_code)
                    cleaned = clean_text(english_text)
                    if not cleaned:
                        raise ValueError("Le texte ne contient aucun mot exploitable après nettoyage.")
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))
                    st.stop()

                if language_code != "en":
                    st.markdown("**Traduction anglaise**")
                    st.write(english_text)
                predicted, score, score_name = score_review(model, cleaned)
                confidence = score
                sentiment_direction = "positif" if predicted else "négatif"
                result_col, detail_col = st.columns([1, 1.5])
                with result_col:
                    with st.container(border=True):
                        sentiment = "Positif" if predicted else "Négatif"
                        st.metric("Sentiment prédit", sentiment)
                        if "Probabilité" in score_name:
                            st.metric("Confiance estimée", f"{confidence:.0%}")
                        elif "non calibré" in score_name:
                            st.metric(f"Indice orienté {sentiment_direction}", f"{score:.0%}")
                        else:
                            st.metric("Score", "Non disponible")
                        st.caption(score_name)
                with detail_col:
                    with st.container(border=True):
                        st.subheader("Lecture du résultat")
                        if "Probabilité" in score_name or "non calibré" in score_name:
                            score_label = "Probabilité" if "Probabilité" in score_name else "Indice"
                            score_note = "" if "Probabilité" in score_name else " (échelle indicative, non calibrée)"
                            st.write(f"{score_label} orientée {sentiment_direction} : **{score:.0%}**{score_note}")
                            st.progress(float(np.clip(score, 0, 1)))
                            if 0.40 <= confidence <= 0.60:
                                st.warning(
                                    "Le score est proche du seuil de décision. L’avis peut être ambigu ; "
                                    "relisez-le avant de tirer une conclusion."
                                )
                            else:
                                st.success("Le score s’éloigne du seuil de décision pour cet avis.")
                        else:
                            st.info("Le modèle ne fournit pas de score permettant d’estimer l’ambiguïté.")

                with st.expander("Voir le texte anglais après nettoyage"):
                    st.code(cleaned, language="text")

                # Explication locale disponible pour les pipelines linéaires sauvegardés.
                try:
                    steps = model.named_steps
                    vectorizer = next(step for step in steps.values() if hasattr(step, "vocabulary_"))
                    classifier = next(step for step in steps.values() if hasattr(step, "coef_"))
                    vector = vectorizer.transform([cleaned])
                    feature_names = vectorizer.get_feature_names_out()
                    coefficients = np.asarray(classifier.coef_)
                    classes = list(classifier.classes_)
                    positive_index = class_index(classes, positive=True)
                    weights = coefficients[0] if coefficients.shape[0] == 1 else coefficients[positive_index]
                    if len(classes) == 2 and positive_index == 0:
                        weights = -weights
                    indices = vector.nonzero()[1]
                    contributions = pd.DataFrame({
                        "Terme": feature_names[indices],
                        "Contribution": np.asarray(vector[0, indices].toarray()).ravel() * weights[indices],
                    })
                    if not contributions.empty:
                        pos, neg = st.columns(2)
                        with pos:
                            st.markdown("**Termes allant vers le positif**")
                            top = contributions.nlargest(5, "Contribution")
                            st.dataframe(
                                top[top["Contribution"] > 0],
                                hide_index=True,
                                width="stretch",
                                alt="Termes de l’avis qui contribuent le plus à la classe positive.",
                            )
                        with neg:
                            st.markdown("**Termes allant vers le négatif**")
                            bottom = contributions.nsmallest(5, "Contribution")
                            st.dataframe(
                                bottom[bottom["Contribution"] < 0],
                                hide_index=True,
                                width="stretch",
                                alt="Termes de l’avis qui contribuent le plus à la classe négative.",
                            )
                    else:
                        st.info("Les mots de cet avis sont absents du vocabulaire appris par le modèle.")
                except (AttributeError, StopIteration, KeyError, ValueError, IndexError):
                    st.caption("L’explication par termes n’est pas disponible pour ce modèle.")

    st.caption("Les avis français et arabes sont traduits localement vers l’anglais avant leur analyse par le pipeline IMDB.")

with tab_eval:
    show_evaluation(load_metrics(), model=model, model_name=active_model_name)

with tab_about:
    show_method()

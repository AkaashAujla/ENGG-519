from dotenv import load_dotenv
from pathlib import Path
import streamlit as st
import os
import glob
import json

# Load environment variables from .env
load_dotenv(dotenv_path=Path(__file__).parent / '.env', override=True)

# Import Gemini SDK
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except Exception as e:
    st.error(f"Failed to import google.genai: {e}")
    genai = None
    types = None
    GENAI_AVAILABLE = False

# Page configuration
st.set_page_config(page_title="Melanoma AI — Gemini Chat", layout="centered")
st.title("Melanoma AI — Gemini Chat Interface")

# Get API key from environment
api_key = os.getenv("GEMINI_API_KEY", "")
if not api_key:
    st.warning("GEMINI_API_KEY not found. Create a .env file with GEMINI_API_KEY=YOUR_KEY and restart.")

# ---- Cached Gemini client ----
@st.cache_resource
def _create_client_for_key(key):
    "Create and cache a Gemini client for the given API key."
    if not key or not GENAI_AVAILABLE:
        return None
    try:
        return genai.Client(api_key=key)
    except Exception as e:
        st.error(f"Failed to create Gemini client: {e}")
        return None

def get_persistent_client():
    "Return a genai client using the current GEMINI_API_KEY (or None)."
    key = os.getenv("GEMINI_API_KEY", "")
    if not key or not GENAI_AVAILABLE:
        return None
    return _create_client_for_key(key)

persistent_client = get_persistent_client()

# ---- Helper: find prediction JSON by name and age ----
PRED_DIR = "predictions"

def find_prediction_by_name_age(name, age, pred_dir=PRED_DIR):
    "Return path and loaded JSON matching name & age. Most-recent file wins."
    files = glob.glob(os.path.join(pred_dir, "pred_*.json"))
    matches = []
    for f in files:
        try:
            with open(f, "r") as fh:
                rec = json.load(fh)
            # Normalize and compare
            if (str(rec.get("name", "")).strip().lower() == str(name).strip().lower() and 
                str(rec.get("age", "")).strip() == str(age).strip()):
                matches.append((os.path.getmtime(f), f, rec))
        except Exception:
            continue
    if not matches:
        return None, None
    matches.sort(reverse=True, key=lambda x: x[0])
    return matches[0][1], matches[0][2]

# ---- Create chat session ----
def create_new_chat_session(client, system_instruction, record=None):
    "Create a Gemini chat session with a system instruction and optional initial context record."
    if client is None or types is None:
        return None
    
    cfg = types.GenerateContentConfig(system_instruction=system_instruction)
    gemini_history = []
    
    if record:
        record_text = "Patient record: " + json.dumps(record)
        gemini_history.append(types.Content(role="user", parts=[types.Part(text=record_text)]))
    
    try:
        return client.chats.create(model="gemini-2.5-flash", config=cfg, history=gemini_history)
    except Exception as e:
        st.error(f"Failed to create chat session: {e}")
        return None

# ---- Deterministic risk assessment ----
def compute_local_risk(record):
    "Return (level, reason). Level in {'high', 'medium', 'low', 'unknown'}."
    if not record:
        return "unknown", "No record loaded"
    
    pred = str(record.get("prediction", "")).lower()
    probs = record.get("probabilities", [])

    if any(keyword in pred for keyword in ["mel", "melanoma"]):
        return "high", "Model predicts melanoma-like label"

    if probs:
        max_p = max(probs)
        if max_p >= 0.7:
            return "medium", f"Model confident (p={max_p:.2f}) for a non-melanoma label"
        if max_p >= 0.25:
            return "low", f"Model uncertain (p={max_p:.2f})"
    
    return "low", "No strong model indicators"

RISK_COLORS = {
    "high": ("#ffd6d6", "#8b0000"),
    "medium": ("#fff4d6", "#7a5500"),
    "low": ("#dff0df", "#0b4d1b"),
    "unknown": ("#ececec", "#333333")
}

# ---- Session state initialization ----
if "messages" not in st.session_state:
    st.session_state.messages = []
if "gemini_chat" not in st.session_state:
    st.session_state.gemini_chat = None
if "loaded_record" not in st.session_state:
    st.session_state.loaded_record = None
if "starter_sent" not in st.session_state:
    st.session_state.starter_sent = False

# ---- Initial form: Name, Age, Role ----
with st.form(key="init_form"):
    st.markdown("### Start session — enter Name and Age and choose role")
    col1, col2 = st.columns([2, 1])
    with col1:
        form_name = st.text_input("Name", value="")
    with col2:
        form_age = st.text_input("Age", value="")
    role = st.selectbox("Role", ["Patient", "Physician"])
    submitted = st.form_submit_button("Load Record & Start Chat")

def stream_gemini_response(chat_obj, prompt_text):
    "Stream a response from Gemini and return the full text."
    full = ""
    try:
        stream = chat_obj.send_message_stream(prompt_text)
        for chunk in stream:
            if getattr(chunk, "text", None):
                full += chunk.text
        return full
    except Exception as e:
        return f"[Error streaming from Gemini: {e}]"

# ---- Handle form submission ----
if submitted:
    if not form_name or not form_age:
        st.error("Please enter both Name and Age.")
    else:
        file_path, record = find_prediction_by_name_age(form_name, form_age)
        if record is None:
            st.error(f"No record found for name '{form_name}' age '{form_age}' in {PRED_DIR}/")
        else:
            st.success(f"✓ Loaded record from `{os.path.basename(file_path)}`")
            st.session_state.loaded_record = record
            st.session_state.starter_sent = False
            st.session_state.messages = []  # Clear previous messages

            # Set system instruction based on role
            if role == "Patient":
                sys_instr = (
                    "You are a medical assistant speaking to a patient that interacts with the patients in the check-up rooms."
                    "Use simple, non-technical language to describe a simple outline for the patient"
                    "Explain the result, provide practical next steps and reassurance, and suggest when to seek medical evaluation if something happens later when they are not in the hospital or clinic."
                )
            else:
                sys_instr = (
                    "You are a clinical assistant for a physician. Use technical language, provide concise evidence-based suggestions, "
                    "you are only interacting with the physician in the check-up rooms, and produce copy-pasteable notes suitable for a chart or referral letter."
                )

            if persistent_client is None:
                st.warning("Gemini client not available. API key may be missing or invalid. Showing local summary only.")
                pred = record.get("prediction", "(unknown)")
                probs = record.get("probabilities", [])
                top_p = max(probs) if probs else None
                st.markdown("**Local summary (no Gemini)**")
                st.write(f"Name: {record.get('name')}, Age: {record.get('age')}, Prediction: {pred} (p={top_p})")
            else:
                st.session_state.gemini_chat = create_new_chat_session(
                    persistent_client, 
                    sys_instr, 
                    record=record
                )

# ---- Generate initial assessment ----
if (st.session_state.loaded_record and 
    st.session_state.gemini_chat and 
    not st.session_state.starter_sent):

    risk_level, risk_reason = compute_local_risk(st.session_state.loaded_record)

    starter_prompt = (
        "Please summarize the patient record and provide an initial assessment appropriate for the selected role. "
        "Be concise. Mention the prediction label and an overall risk level (low/medium/high) and suggest next steps."
    )

    assistant_text = stream_gemini_response(st.session_state.gemini_chat, starter_prompt)

    # Display assistant response and risk box side-by-side
    left, right = st.columns([4, 1])
    with left:
        st.markdown("**Assistant (initial assessment):**")
        st.write(assistant_text)
    with right:
        bg, color = RISK_COLORS.get(risk_level, RISK_COLORS["unknown"])
        st.markdown(
            f"<div style='padding:12px;border-radius:8px;background:{bg};color:{color};text-align:center'>"
            f"<strong>Risk: {risk_level.upper()}</strong><br><small>{risk_reason}</small>"
            "</div>",
            unsafe_allow_html=True
        )

    st.session_state.messages.append({"role": "assistant", "content": assistant_text})
    st.session_state.starter_sent = True

# ---- Display chat history ----
if st.session_state.messages:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# ---- Chat input loop ----
if prompt := st.chat_input("Ask a question..."):
    if persistent_client is None or st.session_state.gemini_chat is None:
        st.warning("Gemini not configured. Please check your API key and try loading a record again.")
    else:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Stream assistant response
        active_chat = st.session_state.gemini_chat
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            try:
                response_stream = active_chat.send_message_stream(prompt)
                for chunk in response_stream:
                    if getattr(chunk, "text", None):
                        full_response += chunk.text
                        placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"Error sending message to Gemini: {e}")
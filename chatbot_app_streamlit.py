# chatbot_app_streamlit.py
from dotenv import load_dotenv
load_dotenv(dotenv_path=".env", override=True)

import streamlit as st
import os
import glob
import json
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

try:
    from google import genai
    from google.genai import types
    from google.genai import parts as _parts

except Exception:
    genai = None
    types = None

st.set_page_config(page_title="Melanoma AI — Gemini Chat", layout="centered")
st.title("Melanoma AI — Gemini Chat Interface")

# ---- Gemini API key ----
# Create a .env file with:
api_key = os.getenv("GEMINI_API_KEY", "")
st.write("DEBUG - API key loaded?", bool(api_key))
if not api_key:
    st.warning("GEMINI_API_KEY not found. Create a .env file with GEMINI_API_KEY=YOUR_KEY and restart.")
    # still allow local fallback

# ---- Cached Gemini client ----
@st.cache_resource
def get_persistent_client(key):
    if genai is None or not key:
        return None
    return genai.Client(api_key=key)

persistent_client = get_persistent_client(api_key)

# ---- helper: find prediction JSON by name+age ----
PRED_DIR = "predictions"

def find_prediction_by_name_age(name, age, pred_dir=PRED_DIR):
    """Return path and loaded JSON matching name & age (string compare). Most-recent wins."""
    files = glob.glob(os.path.join(pred_dir, "pred_*.json"))
    matches = []
    for f in files:
        try:
            with open(f, "r") as fh:
                rec = json.load(fh)
            # normalize and compare
            if str(rec.get("name","")).strip().lower() == str(name).strip().lower() and str(rec.get("age","")).strip() == str(age).strip():
                matches.append((os.path.getmtime(f), f, rec))
        except Exception:
            continue
    if not matches:
        return None, None
    matches.sort(reverse=True, key=lambda x: x[0])
    return matches[0][1], matches[0][2]

# ---- Create session helper ----
def create_new_chat_session(client, system_instruction, record=None, history=None):
    """Create a Gemini chat session with a system instruction and optional initial context record."""
    if client is None or types is None:
        return None
    cfg = types.GenerateContentConfig(system_instruction=system_instruction)
    gemini_history = []
    
    if record:
        record_text = "Patient record: " + json.dumps(record)
        gemini_history.append(types.Content(role="user", parts=[types.Part(text=record_text)]))

    if history:
        for msg in history:
            if msg.get("role") and msg.get("content"):
                role = "user" if msg["role"] == "user" else "model"
                gemini_history.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))

    return client.chats.create(model="gemini-2.5-flash", config=cfg, history=gemini_history)

# ---- Deterministic risk box logic ----
def compute_local_risk(record):
    """Return (level, reason). level in {'high','medium','low','unknown'}."""
    if not record:
        return "unknown", "No record loaded"
    pred = str(record.get("prediction","")).lower()
    probs = record.get("probabilities", [])

    if any(k in pred for k in ["mel", "melanoma"]):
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

# ---- Session state: messages + chat object + loaded record + starter flag ----
if "messages" not in st.session_state:
    st.session_state.messages = []
if "gemini_chat" not in st.session_state:
    st.session_state.gemini_chat = None
if "loaded_record" not in st.session_state:
    st.session_state.loaded_record = None
if "starter_sent" not in st.session_state:
    st.session_state.starter_sent = False

# ---- Initial small form: Name, Age, Role ----
with st.form(key="init_form"):
    st.markdown("### Start session — enter Name and Age and choose role")
    col1, col2 = st.columns([2,1])
    with col1:
        form_name = st.text_input("Name", value="")
    with col2:
        form_age = st.text_input("Age", value="")
    role = st.selectbox("Role", ["Patient", "Physician"])
    submitted = st.form_submit_button("Load Record & Start Chat")

def stream_gemini_response(chat_obj, prompt_text):
    full = ""
    try:
        stream = chat_obj.send_message_stream(prompt_text)
        for chunk in stream:
            if getattr(chunk, "text", None):
                full += chunk.text
        return full
    except Exception as e:
        return f"[Error streaming from Gemini: {e}]"

# When form submitted: find JSON and create chat
if submitted:
    if not form_name or not form_age:
        st.error("Please enter both Name and Age.")
    else:
        file_path, record = find_prediction_by_name_age(form_name, form_age)
        if record is None:
            st.error(f"No record found for name '{form_name}' age '{form_age}' in {PRED_DIR}/")
        else:
            st.success(f"Loaded record from `{os.path.basename(file_path)}`")
            st.session_state.loaded_record = record
            st.session_state.starter_sent = False  # reset

            if role == "Patient":
                sys_instr = (
                    "You are a medical assistant speaking to a patient. Use simple, non-technical language. "
                    "Explain the result, provide practical next steps and reassurance, and suggest when to seek medical evaluation."
                )
            else:
                sys_instr = (
                    "You are a clinical assistant for a physician. Use technical language, provide concise evidence-based suggestions, "
                    "and produce copy-pasteable notes suitable for a chart or referral letter."
                )

            if persistent_client is None:
                st.warning("Gemini client not available (genai package missing or API key not set). Showing local summary only.")
                pred = record.get("prediction","(unknown)")
                probs = record.get("probabilities", [])
                top_p = max(probs) if probs else None
                st.markdown("**Local summary (no Gemini)**")
                st.write(f"Name: {record.get('name')}, Age: {record.get('age')}, Prediction: {pred} (p={top_p})")
                if role == "Patient":
                    st.write("Patient-facing summary: This is a brief non-technical summary you can read aloud.")
                else:
                    st.write("Physician-facing summary: Technical notes and suggested chart text.")
            else:
                try:
                    st.session_state.gemini_chat = create_new_chat_session(persistent_client, sys_instr, record=record)
                except Exception as e:
                    st.error("Failed to create Gemini session: " + str(e))
                    st.session_state.gemini_chat = None

if st.session_state.loaded_record and st.session_state.gemini_chat and not st.session_state.starter_sent:

    risk_level, risk_reason = compute_local_risk(st.session_state.loaded_record)

    starter_prompt = (
        "Please summarize the patient record and provide an initial assessment appropriate for the selected role. "
        "Be concise. Mention the prediction label and an overall risk level (low/medium/high) and suggest next steps."
    )

    assistant_text = stream_gemini_response(st.session_state.gemini_chat, starter_prompt)

    # display assistant and risk box side-by-side
    left, right = st.columns([4,1])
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

    # append assistant
    st.session_state.messages.append({"role": "assistant", "content": assistant_text})
    st.session_state.starter_sent = True

# ---- Display previous messages stored in session_state ----
if st.session_state.messages:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# ---- Chat input loop ----
if prompt := st.chat_input("Ask a question..."):
    # local fallback
    if persistent_client is None or st.session_state.gemini_chat is None:
        st.write("Gemini not configured; local fallback echo:")
        st.write("Assistant (local fallback): I heard: " + prompt)
        st.session_state.messages.append({"role":"user","content":prompt})
        st.session_state.messages.append({"role":"assistant","content":"(local fallback) I heard: " + prompt})
    else:
        # display user message
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # stream response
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
                st.session_state.messages.append({"role":"assistant","content":full_response})
            except Exception as e:
                st.error("Error sending message to Gemini: " + str(e))

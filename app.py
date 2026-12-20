
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px

from src.rag_pipeline import generate_answer
from src.retrieval import retrieve_documents


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="RAG Answer Quality Lab",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent

EVALUATION_FILE = (
    PROJECT_ROOT / "evaluation" / "evaluation_results.csv"
)

TEST_FILE = (
    PROJECT_ROOT / "evaluation" / "test_questions.csv"
)


# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>
:root { --line:rgba(137,157,255,.20); }
.stApp { background:linear-gradient(135deg,#081326 0%,#0c1530 55%,#10133a 100%); color:#f5f7ff; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#171d48,#111a3b); border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div { padding:0 1rem 1rem !important; }
[data-testid="stSidebarHeader"] {
    height:0 !important;
    min-height:0 !important;
    padding:0 !important;
    margin:0 !important;
    display:none !important;
}
[data-testid="stSidebarContent"] {
    padding-top:0 !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top:0 !important;
}
[data-testid="stSidebar"] * { color:#f1f3ff; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#c0c9e5; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:.45rem .5rem; border-radius:10px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(135,90,255,.15); }
.main-title { color:#f7f8ff; font-size:clamp(2rem,3.5vw,2.8rem); font-weight:850; letter-spacing:-1.2px; }
.subtitle { color:#c0c9e5; font-size:1.05rem; margin:.5rem 0 1.15rem; }
.eyebrow { color:#a99aff; text-transform:uppercase; letter-spacing:2px; font-size:.72rem; font-weight:800; margin-bottom:.55rem; }
.hero-panel { position:relative; overflow:hidden; border:1px solid rgba(139,120,255,.36); border-radius:20px; padding:1.7rem 1.8rem; margin:.5rem 0 1.35rem; background:radial-gradient(circle at 85% 35%,rgba(114,73,255,.42),transparent 28%),linear-gradient(115deg,#171d52,#24206d 55%,#111b49); box-shadow:0 18px 55px rgba(0,0,0,.24); }
.hero-copy { position:relative; z-index:2; max-width:790px; }
.hero-title { font-size:clamp(2rem,4vw,3rem); font-weight:850; line-height:1.08; letter-spacing:-1.5px; color:#fff; }
.hero-subtitle { color:#cbd5f5; font-size:1.05rem; margin:.55rem 0 1.1rem; }
.topic-pills { display:flex; flex-wrap:wrap; gap:.55rem; }
.topic-pill { display:inline-block; padding:.48rem .85rem; border:1px solid rgba(167,180,255,.28); background:rgba(17,28,68,.58); border-radius:999px; color:#f4f5ff; font-size:.88rem; }
.section-label { color:#f4f5ff; font-size:1.1rem; font-weight:800; margin:1.1rem 0 .65rem; }
div[data-testid="stChatMessage"] { background:linear-gradient(120deg,rgba(31,35,83,.92),rgba(20,38,65,.95)); border:1px solid var(--line); border-radius:16px; padding:1rem 1.2rem; margin:.8rem 0; }
[data-testid="stChatMessageAvatar"],[data-testid="stChatMessageAvatarUser"],[data-testid="stChatMessageAvatarAssistant"] { display:none !important; }
[data-testid="stChatInput"] { border:1.5px solid #9c70ff !important; border-radius:22px !important; background:#172442 !important; box-shadow:0 8px 30px rgba(0,0,0,.25); }
[data-testid="stChatInput"] textarea { color:#f5f7ff !important; }
div[data-testid="stMetric"] { background:linear-gradient(140deg,#1b2550,#142844); border:1px solid var(--line); padding:1rem; border-radius:15px; }
hr { border-color:var(--line); }
[data-testid="stSidebar"] {
    background: linear-gradient(165deg, #171b3f 0%, #141b3a 48%, #10182f 100%) !important;
    border-right: 1px solid rgba(157, 139, 255, .22) !important;
    min-width: 285px;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.2rem 1rem 1.4rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: .65rem;
}
.sidebar-brand {
    padding: 1.05rem .9rem 1.15rem;
    border: 1px solid rgba(167, 139, 250, .22);
    border-radius: 17px;
    background: linear-gradient(135deg, rgba(103, 70, 190, .28), rgba(35, 52, 102, .35));
    margin: .1rem 0 .55rem;
}
.sidebar-brand-title {
    color: #ffffff;
    font-size: 1.25rem;
    line-height: 1.2;
    font-weight: 850;
    letter-spacing: -.35px;

    white-space: nowrap;
}
.sidebar-brand-subtitle {
    color: #b9c4e8;
    font-size: .78rem;
    margin-top: .55rem;
}
.sidebar-kicker {
    color: #9f9bcf;
    font-size: .68rem;
    font-weight: 800;
    letter-spacing: 1.7px;
    margin: .35rem .25rem .15rem;
    text-transform: uppercase;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    color: #aeb9dc !important;
    font-size: .78rem;
    font-weight: 750;
    margin: .2rem .25rem .25rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    gap: .35rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(170,180,230,.08);
    border-radius: 12px;
    padding: .62rem .7rem !important;
    margin: 0 !important;
    transition: background .18s ease, border-color .18s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
    background: rgba(132, 100, 255, .15) !important;
    border-color: rgba(167, 139, 250, .35) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(100deg, rgba(115, 72, 220, .55), rgba(64, 82, 177, .42)) !important;
    border-color: rgba(177, 151, 255, .58) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label p {
    color: #eef0ff !important;
    font-weight: 650;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button {
    background: linear-gradient(100deg, #39266f, #263d78) !important;
    border: 1px solid rgba(173, 147, 255, .55) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-weight: 700;
    min-height: 2.75rem;
    margin-top: .45rem;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
    background: linear-gradient(100deg, #6540bd, #3454a0) !important;
    border-color: #bba5ff !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(169, 179, 230, .16) !important;
    margin: .55rem 0 !important;
}


/* Hide Streamlit chrome: Deploy and three-dot menu */
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stHeader"] [data-testid="stToolbar"],
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
button[title="View app options"],
button[aria-label="Main menu"],
[data-testid="stHeaderActionElements"] {
    display: none !important;
}

/* Cleaner, calmer sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #121a35 0%, #10182d 100%) !important;
    border-right: 1px solid rgba(151, 164, 220, .14) !important;
    min-width: 270px;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.1rem .85rem 1.25rem !important;
}
.sidebar-brand {
    background: transparent !important;
    border: 0 !important;
    border-bottom: 1px solid rgba(166, 177, 225, .18) !important;
    border-radius: 0 !important;
    padding: .35rem .45rem 1.2rem !important;
    margin: 0 0 .65rem !important;
    box-shadow: none !important;
}
.sidebar-brand-title {
    font-size: 1.16rem !important;
    letter-spacing: -.25px !important;
}
.sidebar-brand-subtitle {
    color: #9eaccb !important;
    font-size: .76rem !important;
}
.sidebar-kicker {
    color: #8796bb !important;
    font-size: .62rem !important;
    letter-spacing: 1.25px !important;
    line-height: 1.6 !important;
    margin: .4rem .45rem .85rem !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    color: #93a2c5 !important;
    font-size: .67rem !important;
    letter-spacing: 1.2px !important;
    font-weight: 800 !important;
    margin: .15rem .45rem .45rem !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    gap: .28rem !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: .58rem .68rem !important;
    min-height: 42px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
    background: rgba(139, 120, 255, .09) !important;
    border-color: rgba(139, 120, 255, .16) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(111, 82, 205, .30), rgba(72, 91, 160, .15)) !important;
    border: 1px solid rgba(157, 139, 255, .28) !important;
    box-shadow: inset 3px 0 0 #9b82ff;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label p {
    color: #e4e9fa !important;
    font-size: .86rem !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button {
    background: rgba(118, 101, 190, .13) !important;
    border: 1px solid rgba(157, 139, 255, .32) !important;
    border-radius: 10px !important;
    color: #e6e9ff !important;
    font-size: .82rem !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
    background: rgba(118, 101, 190, .24) !important;
    border-color: rgba(185, 165, 255, .55) !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(166, 177, 225, .13) !important;
    margin: .55rem .15rem !important;
}

/* Hide Streamlit's native sidebar expand/collapse arrow controls */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarHeader"] button,
[data-testid="stSidebar"] button[data-testid="stBaseButton-header"],
[data-testid="stSidebar"] button[kind="header"] {
    display: none !important;
}


/* Refined chat input: compact, aligned and consistent with the purple theme */
[data-testid="stBottom"] {
    background: linear-gradient(180deg, rgba(8, 15, 32, 0), rgba(8, 15, 32, .96) 24%) !important;
    padding-top: 1rem !important;
}
[data-testid="stChatInput"] {
    max-width: 100% !important;
    min-height: 62px !important;
    padding: 5px 8px 5px 16px !important;
    border: 1px solid rgba(169, 140, 255, .72) !important;
    border-radius: 18px !important;
    background: linear-gradient(110deg, #182744, #202846) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, .28), 0 0 0 3px rgba(139, 105, 255, .07) !important;
    transition: border-color .18s ease, box-shadow .18s ease !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #b8a0ff !important;
    box-shadow: 0 8px 30px rgba(0, 0, 0, .30), 0 0 0 3px rgba(156, 112, 255, .18) !important;
}
[data-testid="stChatInput"] textarea {
    color: #f5f7ff !important;
    background: transparent !important;
    font-size: .98rem !important;
    line-height: 1.45 !important;
    padding: 13px 8px !important;
    min-height: 46px !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #aeb9d2 !important;
    opacity: 1 !important;
}
[data-testid="stChatInput"] button {
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    border-radius: 12px !important;
    background: linear-gradient(135deg, #7655d9, #5940ad) !important;
    border: 1px solid rgba(197, 179, 255, .35) !important;
    color: #ffffff !important;
    margin: 0 2px 0 6px !important;
    transition: transform .18s ease, filter .18s ease !important;
}
[data-testid="stChatInput"] button:hover {
    filter: brightness(1.15) !important;
    transform: translateY(-1px) !important;
}
.rag-inline-mic-button {
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    border-radius: 12px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: none !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# SESSION STATE
# ---------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "evaluation_status" not in st.session_state:
    st.session_state.evaluation_status = False


# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.markdown("""
<div class="sidebar-brand">
  <div class="sidebar-brand-title">RAG Answer Quality Lab</div>
  <div class="sidebar-brand-subtitle">AI-Powered Knowledge Assistant</div>
</div>
<div class="sidebar-kicker">RETRIEVAL · GENERATION · EVALUATION</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "AI Chatbot",
        "Evaluation Dashboard",
        "About Project"
    ]
)

st.sidebar.divider()

if st.sidebar.button("Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.rerun()


# =================================
# AI CHATBOT PAGE
# =================================

if page == "AI Chatbot":

    st.markdown("""
    <div class="hero-panel">
      <div class="hero-copy">
        <div class="hero-title">AI Knowledge Assistant</div>
        <div class="hero-subtitle">Ask questions from your Python and Data Science knowledge base.</div>
        <div class="topic-pills">
          <span class="topic-pill">🐍 Python</span>
          <span class="topic-pill">📊 NumPy</span>
          <span class="topic-pill">▦ Pandas</span>
          <span class="topic-pill">📈 Matplotlib</span>
          <span class="topic-pill">⚙ Scikit-learn</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown('<div class="section-label">💡 Try asking:</div>', unsafe_allow_html=True)
        sample_questions = [
            "What is data cleaning?",
            "Explain overfitting in ML.",
            "What is a Pandas DataFrame?",
            "NumPy vs Pandas?"
        ]
        sample_cols = st.columns(4)
        for i, (col, sample) in enumerate(zip(sample_cols, sample_questions)):
            with col:
                if st.button(sample, key=f"sample_question_{i}", use_container_width=True):
                    st.session_state["selected_prompt"] = sample
                    st.rerun()

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


    # Inline microphone for live voice-to-text in the native chat input.
    # The controller is stored on the parent page so it survives Streamlit reruns.
    components.html(
        """
        <script>
        (() => {
          const win = window.parent;
          const doc = win.document;

          if (win.__ragInlineVoice && win.__ragInlineVoice.install) {
            win.__ragInlineVoice.install();
            return;
          }

          const SpeechRecognition =
            win.SpeechRecognition || win.webkitSpeechRecognition;

          const state = {
            listening: false,
            recognition: null,
            restartTimer: null,
            baseText: "",
            finalText: "",
            mic: null,
            observer: null
          };

          const micIcon = `
            <svg viewBox="0 0 24 24" width="20" height="20"
                 fill="none" stroke="currentColor" stroke-width="2"
                 stroke-linecap="round" stroke-linejoin="round"
                 aria-hidden="true">
              <rect x="9" y="2.5" width="6" height="12" rx="3"></rect>
              <path d="M5.5 11.5a6.5 6.5 0 0 0 13 0"></path>
              <path d="M12 18v3.5M8.5 21.5h7"></path>
            </svg>`;

          function getChat() {
            return doc.querySelector('[data-testid="stChatInput"]');
          }

          function getTextarea() {
            const chat = getChat();
            return chat ? chat.querySelector("textarea") : null;
          }

          function writeText(value) {
            const textarea = getTextarea();
            if (!textarea) return;

            const setter = Object.getOwnPropertyDescriptor(
              win.HTMLTextAreaElement.prototype, "value"
            ).set;
            setter.call(textarea, value);
            textarea.dispatchEvent(new win.Event("input", { bubbles: true }));
          }

          function paintMic() {
            if (!state.mic || !state.mic.isConnected) return;

            if (state.listening) {
              state.mic.innerHTML = `
                <svg viewBox="0 0 24 24" width="18" height="18"
                     fill="currentColor" aria-hidden="true">
                  <rect x="6" y="6" width="12" height="12" rx="2"></rect>
                </svg>`;
              state.mic.title = "Stop voice typing";
              state.mic.setAttribute("aria-label", "Stop voice typing");
              state.mic.style.background = "#a52f59";
              state.mic.style.borderColor = "#e28aa8";
            } else {
              state.mic.innerHTML = micIcon;
              state.mic.title = "Start voice typing";
              state.mic.setAttribute("aria-label", "Start voice typing");
              state.mic.style.background = "rgba(112,82,190,.28)";
              state.mic.style.borderColor = "#a98cff";
            }
          }

          function stopVoice(clearDraft) {
            state.listening = false;
            if (state.restartTimer) {
              win.clearTimeout(state.restartTimer);
              state.restartTimer = null;
            }

            const active = state.recognition;
            state.recognition = null;
            if (active) {
              active.onend = null;
              try { active.stop(); } catch (e) {}
            }

            if (clearDraft) {
              state.baseText = "";
              state.finalText = "";
            }
            paintMic();
          }

          function startRecognitionSession() {
            if (!state.listening || !SpeechRecognition) return;

            const recognition = new SpeechRecognition();
            state.recognition = recognition;
            recognition.lang = "en-IN";
            recognition.continuous = true;
            recognition.interimResults = true;
            recognition.maxAlternatives = 1;

            recognition.onresult = (event) => {
              let interimText = "";

              for (let i = event.resultIndex; i < event.results.length; i++) {
                const transcript = event.results[i][0].transcript.trim();
                if (!transcript) continue;

                if (event.results[i].isFinal) {
                  state.finalText = [state.finalText, transcript]
                    .filter(Boolean).join(" ");
                } else {
                  interimText = [interimText, transcript]
                    .filter(Boolean).join(" ");
                }
              }

              const completeText = [
                state.baseText,
                state.finalText,
                interimText
              ].filter(Boolean).join(" ").trim();

              writeText(completeText);
            };

            recognition.onerror = (event) => {
              if (event.error === "not-allowed" ||
                  event.error === "service-not-allowed") {
                stopVoice(false);
                win.alert("Please allow microphone access in your browser, then click the mic again.");
              }
              // no-speech / network / aborted are retried by onend.
            };

            recognition.onend = () => {
              if (state.recognition !== recognition) return;
              state.recognition = null;

              if (state.listening) {
                state.restartTimer = win.setTimeout(() => {
                  state.restartTimer = null;
                  startRecognitionSession();
                }, 300);
              }
            };

            try {
              recognition.start();
            } catch (error) {
              if (state.listening) {
                state.restartTimer = win.setTimeout(() => {
                  state.restartTimer = null;
                  startRecognitionSession();
                }, 700);
              }
            }
          }

          function toggleMic() {
            if (state.listening) {
              stopVoice(false);
              return;
            }

            if (!SpeechRecognition) {
              win.alert("Live voice typing is supported in Google Chrome or Microsoft Edge.");
              return;
            }

            const textarea = getTextarea();
            state.baseText = textarea ? textarea.value.trim() : "";
            state.finalText = "";
            state.listening = true;
            paintMic();
            startRecognitionSession();
          }

          function installMic() {
            const chat = getChat();
            if (!chat) return;

            let mic = chat.querySelector(".rag-inline-mic-button");
            if (!mic) {
              mic = doc.createElement("button");
              mic.type = "button";
              mic.className = "rag-inline-mic-button";
              mic.innerHTML = micIcon;

              Object.assign(mic.style, {
                position: "absolute",
                right: "3.15rem",
                top: "50%",
                transform: "translateY(-50%)",
                zIndex: "50",
                width: "2.25rem",
                height: "2.25rem",
                display: "grid",
                placeItems: "center",
                padding: "0",
                borderRadius: "50%",
                border: "1px solid #a98cff",
                background: "rgba(112,82,190,.28)",
                color: "#ffffff",
                cursor: "pointer",
                boxShadow: "0 2px 8px rgba(0,0,0,.22)"
              });

              mic.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                toggleMic();
              });

              chat.style.position = "relative";
              const textarea = chat.querySelector("textarea");
              if (textarea) textarea.style.paddingRight = "6rem";
              chat.appendChild(mic);
            }

            state.mic = mic;
            paintMic();
          }

          // When a question is submitted, stop dictation and clear its transcript
          // state. The next mic click starts a fresh transcript in the new input.
          doc.addEventListener("submit", (event) => {
            const chat = getChat();
            if (chat && event.target && event.target.contains(chat)) {
              stopVoice(true);
            }
          }, true);

          state.install = installMic;
          state.stop = stopVoice;
          win.__ragInlineVoice = state;

          installMic();
          state.observer = new win.MutationObserver(installMic);
          state.observer.observe(doc.body, { childList: true, subtree: true });
        })();
        </script>
        """,
        height=0,
        width=0,
    )

    # Chat input
    question = st.chat_input(
        "Ask anything about Python, Pandas, NumPy..."
    )

    if not question and st.session_state.get("selected_prompt"):
        question = st.session_state.pop("selected_prompt")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Generating answer..."):

                try:
                    retrieval_result = retrieve_documents(
                        question,
                        k=5
                    )

                    answer = generate_answer(
                        question,
                        context=retrieval_result["context"]
                    )

                    sources = retrieval_result.get("sources", [])

                    st.markdown(answer)


                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    error_message = f"Error: {error}"

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })


# =================================
# EVALUATION DASHBOARD
# =================================

elif page == "Evaluation Dashboard":

    st.markdown(
        '<div class="eyebrow">MEASURE • IMPROVE • VALIDATE</div><div class="main-title">RAG Evaluation Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Measure retrieval performance and answer quality.</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Run Evaluation")

    st.info(
        "Evaluation uses the questions in evaluation/test_questions.csv "
        "and generates answers using the configured LLM."
    )

    if st.button("Run Evaluation", type="primary"):

        if not TEST_FILE.exists():
            st.error("Test questions CSV file not found.")

        else:

            try:
                from src.evaluation import main

                with st.spinner(
                    "Running evaluation. Please wait..."
                ):
                    main()

                st.session_state.evaluation_status = True

                st.success("Evaluation completed successfully!")

            except Exception as error:
                st.error(f"Evaluation failed: {error}")

    st.divider()

    # Load evaluation results
    if EVALUATION_FILE.exists():

        df = pd.read_csv(EVALUATION_FILE)

        st.subheader("Performance Metrics")

        hit_column = "retrieval_hit_at_3"
        faith_column = "faithfulness_similarity_proxy"
        answer_column = "answer_similarity_proxy"

        col1, col2, col3, col4 = st.columns(4)

        total_questions = len(df)

        if hit_column in df.columns:
            retrieval_score = df[hit_column].mean()
        else:
            retrieval_score = 0

        faithfulness_score = (
            df[faith_column].mean()
            if faith_column in df.columns else 0
        )

        answer_score = (
            df[answer_column].mean()
            if answer_column in df.columns else 0
        )

        col1.metric(
            "Total Questions",
            total_questions
        )

        col2.metric(
            "Retrieval Hit@3",
            f"{retrieval_score * 100:.2f}%"
        )

        col3.metric(
            "Faithfulness Proxy",
            f"{faithfulness_score * 100:.2f}%"
        )

        col4.metric(
            "Answer Similarity",
            f"{answer_score * 100:.2f}%"
        )

        st.divider()

        # Charts
        st.subheader("Evaluation Analytics")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            if hit_column in df.columns:

                hit_data = df[hit_column].dropna().value_counts()

                hit_chart = pd.DataFrame({
                    "Result": [
                        "Retrieved",
                        "Not Retrieved"
                    ],
                    "Questions": [
                        int(hit_data.get(1, 0)),
                        int(hit_data.get(0, 0))
                    ]
                })

                fig = px.pie(
                    hit_chart,
                    names="Result",
                    values="Questions",
                    title="Retrieval Performance",
                    hole=0.45
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        with chart_col2:

            similarity_data = pd.DataFrame({
                "Metric": [
                    "Faithfulness Proxy",
                    "Answer Similarity"
                ],
                "Score": [
                    faithfulness_score * 100,
                    answer_score * 100
                ]
            })

            fig = px.bar(
                similarity_data,
                x="Metric",
                y="Score",
                title="Answer Quality Scores",
                range_y=[0, 100],
                text_auto=".2f"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        # Question-wise results
        st.subheader("Question-wise Evaluation Results")

        display_columns = [
            column for column in [
                "question",
                "actual_answer",
                "expected_source",
                "retrieved_sources",
                "retrieval_hit_at_3",
                "faithfulness_similarity_proxy",
                "answer_similarity_proxy"
            ]
            if column in df.columns
        ]

        st.dataframe(
            df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Evaluation Results",
            data=csv_data,
            file_name="evaluation_results.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "No evaluation results found. "
            "Click Run Evaluation to generate results."
        )


# =================================
# ABOUT PROJECT PAGE
# =================================

elif page == "About Project":

    st.markdown(
        '<div class="eyebrow">PROJECT OVERVIEW</div><div class="main-title">About RAG Answer Quality Lab</div>',
        unsafe_allow_html=True
    )

    st.write(
        "An AI-powered Retrieval-Augmented Generation system "
        "for Python and Data Science knowledge."
    )

    st.subheader("Technology Stack")

    technologies = {
        "Frontend": "Streamlit",
        "Programming Language": "Python",
        "LLM": "Groq API",
        "Embedding Model": "all-MiniLM-L6-v2",
        "Vector Database": "FAISS",
        "Data Processing": "Pandas, NumPy",
        "Evaluation": "Scikit-learn"
    }

    for technology, tool in technologies.items():
        st.write(f"**{technology}:** {tool}")

    st.subheader("Knowledge Base")

    st.write("20 PDF documents covering:")

    st.markdown("""
    - Python Basics and Control Flow
    - Python Data Structures and Exceptions
    - NumPy
    - Pandas
    - Matplotlib
    - Statistics and Mathematics
    - Scikit-learn
    """)

    st.success(
        "RAG Answer Quality Lab - AI-powered knowledge assistant."
    )

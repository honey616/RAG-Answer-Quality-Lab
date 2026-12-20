
from pathlib import Path

import pandas as pd
import streamlit as st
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
/* Compact native Streamlit chat input */
[data-testid="stChatInput"] {
    background: rgba(18, 29, 55, .72) !important;
    border: 1px solid rgba(157, 139, 255, .38) !important;
    border-radius: 15px !important;
    padding: 4px 7px !important;
    min-height: 56px !important;
    height: auto !important;
    box-shadow: 0 5px 18px rgba(0, 0, 0, .14) !important;
    outline: none !important;
    transition: border-color .18s ease, box-shadow .18s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(157, 139, 255, .72) !important;
    box-shadow: 0 0 0 2px rgba(157, 139, 255, .10),
                0 5px 18px rgba(0, 0, 0, .14) !important;
}
[data-testid="stChatInput"] form,
[data-testid="stChatInput"] > div {
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] textarea:focus {
    background: transparent !important;
    border: 0 !important;
    outline: none !important;
    box-shadow: none !important;
    color: #f5f7ff !important;
    height: 44px !important;
    min-height: 44px !important;
    max-height: 44px !important;
    padding: 10px 12px !important;
    font-size: .94rem !important;
    line-height: 1.35 !important;
    caret-color: #b9a8ff !important;
    resize: none !important;
    overflow-y: auto !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #aebbd6 !important;
    opacity: 1 !important;
}
/* Muted send button while the input is empty */
[data-testid="stChatInput"] button {
    background: #414b66 !important;
    border: 1px solid rgba(190, 198, 225, .18) !important;
    border-radius: 10px !important;
    color: #c2c9dc !important;
    width: 36px !important;
    min-width: 36px !important;
    height: 36px !important;
    min-height: 36px !important;
    margin: 3px !important;
    box-shadow: none !important;
    transition: background .18s ease, color .18s ease, transform .18s ease;
}
/* Purple send button when the user has typed text */
[data-testid="stChatInput"]:has(textarea:not(:placeholder-shown)) button:not(:disabled) {
    background: linear-gradient(135deg, #8066dc, #6554bd) !important;
    border-color: rgba(190, 176, 255, .55) !important;
    color: #ffffff !important;
}
[data-testid="stChatInput"] button:not(:disabled):hover {
    filter: brightness(1.10);
    transform: translateY(-1px);
}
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

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

import re
import streamlit as st
from dotenv import load_dotenv

# =========================
# LOAD ENV
# =========================

load_dotenv()

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="YouTube Chatbot",
    page_icon="▶️",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>
    .block-container {
        max-width: 900px;
    }

    [data-testid="stSidebar"] {
        min-width: 340px;
    }

    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .badge-ready {
        background: #d4edda;
        color: #155724;
    }

    .badge-idle {
        background: #fff3cd;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================

st.title("▶️ YouTube Video Chatbot")
st.caption(
    "Paste a YouTube link, load the transcript, and ask anything about the video."
)

# =========================
# HELPER FUNCTIONS
# =========================

def extract_video_id(url):
    pattern = r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})"
    match = re.search(pattern, url)

    if match:
        return match.group(1)

    return None


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# =========================
# CACHED RESOURCES
# =========================

@st.cache_resource
def load_model():

    llm = HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.3-70B-Instruct",
        task="text-generation",
        temperature=0.5,
        max_new_tokens=512,
    )

    return ChatHuggingFace(llm=llm)


@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )


@st.cache_resource
def build_vector_store(video_id):

    try:
        # FIXED VERSION
        transcript_data = YouTubeTranscriptApi.get_transcript(
            video_id,
            languages=["en"]
        )

        transcript = " ".join(
            chunk["text"] for chunk in transcript_data
        )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_text(transcript)

        vector_store = FAISS.from_texts(
            chunks,
            load_embeddings()
        )

        return vector_store, transcript

    except TranscriptsDisabled:
        raise Exception("No captions available for this video.")

    except NoTranscriptFound:
        raise Exception("No English transcript found.")

    except Exception as e:
        raise Exception(f"Transcript fetch failed: {str(e)}")

# =========================
# PROMPT
# =========================

prompt = PromptTemplate(
    template="""
You are a helpful assistant.

Answer ONLY from the provided transcript context.

If the context is insufficient, say:
"This information is not available in the provided context."

Context:
{context}

Question:
{question}
""",
    input_variables=["context", "question"],
)

# =========================
# SIDEBAR
# =========================

st.sidebar.header("🎬 Video Setup")

yt_link = st.sidebar.text_input(
    "YouTube Video URL",
    placeholder="https://www.youtube.com/watch?v=..."
)

load_btn = st.sidebar.button(
    "🔍 Load Transcript",
    use_container_width=True
)

# =========================
# SESSION STATE
# =========================

if "video_loaded" not in st.session_state:
    st.session_state.video_loaded = False
    st.session_state.video_id = None
    st.session_state.messages = []

# =========================
# HANDLE LOAD BUTTON
# =========================

if load_btn and yt_link:

    video_id = extract_video_id(yt_link)

    if not video_id:
        st.sidebar.error("⚠️ Invalid YouTube URL.")
        st.stop()

    # Clear old chat if new video loaded
    if video_id != st.session_state.video_id:
        st.session_state.messages = []

    try:

        with st.spinner("Fetching transcript & building vector store..."):

            vector_store, transcript = build_vector_store(video_id)

        st.session_state.video_loaded = True
        st.session_state.video_id = video_id

        st.sidebar.success("✅ Transcript Loaded Successfully")

    except Exception as e:

        st.sidebar.error(f"❌ {str(e)}")
        st.stop()

elif load_btn and not yt_link:

    st.sidebar.warning("⚠️ Please paste a YouTube URL first.")

# =========================
# MAIN APP
# =========================

if st.session_state.video_loaded:

    st.sidebar.markdown(
        '<span class="status-badge badge-ready">✅ Ready</span>',
        unsafe_allow_html=True
    )

    # Thumbnail
    st.sidebar.image(
        f"https://img.youtube.com/vi/{st.session_state.video_id}/hqdefault.jpg",
        use_container_width=True,
    )

    # Load cached vector store
    vector_store, transcript = build_vector_store(
        st.session_state.video_id
    )

    # Transcript Viewer
    with st.sidebar.expander("📜 Show Transcript"):
        st.write(transcript)

    st.sidebar.divider()

    # Clear chat
    if st.sidebar.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    # =========================
    # BUILD RAG CHAIN
    # =========================

    model = load_model()

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    parser = StrOutputParser()

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    chain = parallel_chain | prompt | model | parser

    # =========================
    # DISPLAY CHAT HISTORY
    # =========================

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # =========================
    # USER INPUT
    # =========================

    user_query = st.chat_input(
        "Ask a question about the video..."
    )

    if user_query:

        # Store user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_query
        })

        with st.chat_message("user"):
            st.write(user_query)

        # Generate response
        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    result = chain.invoke(user_query)

                except Exception as e:

                    result = f"❌ Error generating response: {str(e)}"

            st.write(result)

        # Store assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": result
        })

else:

    st.markdown("---")

    st.info(
        "👈 Paste a YouTube video URL in the sidebar and click "
        "**Load Transcript** to begin."
    )
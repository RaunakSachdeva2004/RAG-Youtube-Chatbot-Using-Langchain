# RAG YouTube Chatbot Using LangChain

- **What It Is:** A Retrieval-Augmented Generation (RAG) web application and LangChain reference pipeline built with Python, Streamlit, FAISS, Ollama, and Groq that enables context-grounded question answering over YouTube video transcripts.
- **Why and What It Achieves:** Eliminates manual navigation of long-form video content and mitigates language model hallucinations by restricting response generation exclusively to semantically retrieved transcript segments, combining private local embedding computation with low-latency cloud LLM inference.
- **How It Works:** Ingests English captions via `youtube-transcript-api`, splits transcripts with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=100`), indexes local `OllamaEmbeddings` (`mxbai-embed-large:latest`) into an in-memory FAISS vector store, and pipes retrieved context chunks into a LangChain Expression Language (LCEL) chain powered by `ChatGroq` (`openai/gpt-oss-120b`, `temperature=0.2`).

---

## Architecture and Pipeline

The application implements a four-stage RAG pipeline across both the interactive Streamlit interface (`app.py`) and the step-by-step prototyping notebook (`RAG chatbot.ipynb`):

1. **Ingestion:** Extracts the YouTube video ID from a standard URL (`v=` query parameter) or raw ID and fetches English captions using `YouTubeTranscriptApi().fetch(video_id, languages=['en'])`. Segments are concatenated into a single transcript string.
2. **Chunking and Indexing:** Splits the transcript into overlapping segments using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=100` in `app.py`; `chunk_size=1000` in `RAG chatbot.ipynb`). Each chunk is embedded locally via `OllamaEmbeddings` (`mxbai-embed-large:latest`) and stored in an in-memory `FAISS` vector index. In `app.py`, the vector store and message history persist across interactions within `st.session_state`.
3. **Retrieval:** Queries the FAISS index via `vector_store.as_retriever()` using similarity search (`k=4` in the notebook pipeline) to fetch the most relevant transcript chunks for a user prompt.
4. **Augmentation and Generation:** Formats retrieved chunks and the user question into a strict grounding `PromptTemplate` instructing the model to answer solely from the provided context. The prompt is executed through an LCEL pipeline (`prompt | llm` in `app.py`; `RunnableParallel` with `RunnablePassthrough`, `RunnableLambda`, and `StrOutputParser` in `RAG chatbot.ipynb`) using `ChatGroq` (`openai/gpt-oss-120b`, `temperature=0.2`).

---

## Tech Stack

| Component | Technology / Package | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.11 | Core runtime environment |
| Web Interface | `streamlit` | Interactive chat UI and session state management |
| Orchestration | `langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters` | RAG pipeline, prompt templates, and LCEL chains |
| Embeddings | `langchain-ollama` (`mxbai-embed-large:latest`) | Local dense vector embedding generation via Ollama |
| Vector Store | `faiss-cpu` | In-memory similarity search and indexing |
| LLM Inference | `langchain-groq` (`openai/gpt-oss-120b`) | Cloud-hosted LLM inference via Groq API |
| Transcript Extraction | `youtube-transcript-api` | Fetching YouTube video captions |
| Configuration | `python-dotenv` | Loading environment variables from `.env` |

---

## Repository Structure

```text
.
├── .devcontainer/
│   └── devcontainer.json   # Python 3.11 Dev Container config with Streamlit on port 8501
├── app.py                  # Streamlit RAG web application
├── RAG chatbot.ipynb       # Step-by-step notebook walkthrough of the RAG and LCEL pipeline
├── requirements.txt        # Pinned Python dependencies
├── .gitignore              # Git ignore rules (.env, venv, caches)
└── README.md               # Project documentation
```

---

## Prerequisites

- **Python:** Version 3.11 recommended (as configured in `.devcontainer/devcontainer.json`).
- **Ollama:** Installed and running locally with the `mxbai-embed-large:latest` embedding model pulled.
- **Groq API Key:** Required for `ChatGroq` inference.

---

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/RaunakSachdeva2004/RAG-Youtube-Chatbot-Using-Langchain.git
cd RAG-Youtube-Chatbot-Using-Langchain
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell / CMD):**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Local Embeddings (Ollama)

Ensure the Ollama service is running and pull the required embedding model:

```bash
ollama pull mxbai-embed-large:latest
```

### 5. Configure Environment Variables

Create a `.env` file in the repository root and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

---

## Usage

### Running the Streamlit Application

Start the local web server:

```bash
streamlit run app.py
```

1. Open the local URL displayed in the terminal (default: `http://localhost:8501`).
2. In the sidebar, enter a standard YouTube video URL (containing `v=<VIDEO_ID>`) or a raw YouTube video ID.
3. Click **Process Video** to fetch the transcript, compute embeddings, and build the FAISS index.
4. Enter questions in the chat input at the bottom of the page to query the video content.

### Running the Notebook

Open `RAG chatbot.ipynb` in Jupyter or VS Code to inspect or run each stage of the pipeline independently (Document Ingestion, Text Splitting, Embedding and Vector Storage, Retrieval, Augmentation, Generation, and LCEL Chain composition).

### Dev Container / GitHub Codespaces

The repository includes `.devcontainer/devcontainer.json` based on `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm`. It automatically installs `requirements.txt`, forwards port `8501`, and launches `streamlit run app.py`. Note that local Ollama connectivity must still be available to the container if running `OllamaEmbeddings` inside a Dev Container.

---

## Technical Notes

- **Caption Requirement:** Transcript extraction relies on English captions (`languages=['en']`). Videos without English captions will raise a fetch error.
- **URL Parsing:** `app.py` extracts the video ID by splitting on `v=` and `&`. For shortened links (such as `youtu.be/<ID>`), paste the raw `<ID>` directly into the input field.
- **Session Scope:** The FAISS vector store and chat history are stored in Streamlit `st.session_state` and are reset when the browser session restarts or a new video is processed.
- **Manual Transcript Input:** The sidebar includes a `manual_transcript` text area widget for future fallback support; the current processing path reads exclusively from `YouTubeTranscriptApi` when a URL or video ID is submitted.

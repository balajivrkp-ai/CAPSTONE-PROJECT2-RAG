# Employee Knowledge Assistant

The Employee Knowledge Assistant is a local Retrieval-Augmented Generation
(RAG) application for answering employee-policy questions. It uses Streamlit
for the chat interface, combines dense FAISS and sparse BM25 retrieval, reranks
candidate passages with a cross-encoder, and generates grounded responses using
OpenAI or Google Gemini. Policy documents and FAISS indexes are stored locally,
while document text is sent to the configured provider for embeddings and
question context is sent for answer generation.

The system supports employee policy documents in text and PDF formats, keeps separate chat sessions, maintains optional in-session conversation memory, and adds a source list to generated answers when retrieved documents match the response.

## Included capabilities

- Streamlit-based employee policy chat interface
- Multiple chat sessions with independent conversation history
- Optional chat memory for resolving follow-up questions
- Document loading and chunking for TXT and PDF files
- Dense semantic retrieval with provider-specific FAISS indexes
- Sparse keyword retrieval with BM25
- Weighted hybrid retrieval with score normalization
- Cross-encoder reranking of the top retrieved candidates
- Grounded answer generation with OpenAI or Gemini
- Source filename attribution based on answer-to-document similarity
- Automatic FAISS index creation when an index is missing
- Manual FAISS index reset from the Streamlit sidebar
- Visible UI errors for initialization, query-memory, retrieval, and LLM failures

## Architecture

```text
User Question
      |
      v
Streamlit Chat UI
      |
      v
Optional Follow-up Query Resolution
      |
      v
Hybrid Retriever
      |-------------------------|
      v                         v
FAISS Semantic Retrieval    BM25 Keyword Retrieval
      |                         |
      +-----------+-------------+
                  v
      Weighted Fusion + Deduplication
                  |
                  v
      Cross-Encoder Re-ranking
                  |
                  v
      LLM Answer Generation
                  |
                  v
      Source Filename Attribution
                  |
                  v
          Chat UI Response
```

### Retrieval pipeline

1. `TextLoader` or `PyPDFLoader` loads policy documents.
2. `RecursiveCharacterTextSplitter` creates overlapping chunks.
3. FAISS retrieves semantically similar chunks.
4. BM25 retrieves relevant chunks using tokenized keyword matching.
5. The hybrid retriever assigns rank-based scores to FAISS results, normalizes
   the dense and BM25 scores, and fuses them using configured weights.
6. The cross-encoder reranks candidate chunks by `(query, document)` relevance.
7. The final chunks become grounded context for the selected LLM.
8. The citation engine uses TF-IDF similarity to select relevant source filenames for a `Sources` list.

## Setup

> **Getting started:** Follow [SETUP.md](SETUP.md) for prerequisites,
> environment creation, API credentials, provider selection, running the app,
> and troubleshooting.

## Jupyter notebook walkthrough

Open `Employee_Knowledge_Assistant_RAG_Walkthrough.ipynb` from the project
root using the project's Python environment. Run its cells in order to inspect
document loading, hybrid retrieval, reranking, optional conversation memory,
grounded answer generation, and citations.

The notebook uses existing modules from `employee_assistant`; it does not
reimplement the pipeline. Cells that build an embedding index, rewrite a
follow-up query, or generate an answer may call the configured external model
provider and incur API charges. Configure the provider's API key in `.env`
before running those cells.

## Project structure

```text
CAPSTONE-PROJECT2-RAG/
|
├── .env.example
├── .gitignore
├── employee_chat_app.py
├── Employee_Knowledge_Assistant_RAG_Walkthrough.ipynb
├── README.md
├── SETUP.md
├── config.yaml
├── requirements.txt
├── tests/
|   ├── conftest.py
|   ├── test_citations.py
|   ├── test_config_and_faiss.py
|   ├── test_document_loader.py
|   ├── test_logic.py
|   └── test_retrieval.py
|
├── data/
|   ├── raw/
|   |   └── employee_policies/
|   |       ├── benefits_documentation.txt
|   |       ├── company_faqs.txt
|   |       ├── leave_policy.txt
|   |       └── travel_policy.pdf
|   └── embeddings/                  # Generated FAISS indexes
|
└── employee_assistant/
    ├── application/
    |   └── logic.py                 # RAG orchestration and LLM setup
    ├── generation/
    |   └── citations.py             # Source filename attribution
    ├── ingestion/
    |   └── document_loader.py       # TXT/PDF loading and chunking
    ├── retrieval/
    |   ├── faiss.py                 # Dense vector retrieval
    |   ├── bm25.py                  # Sparse keyword retrieval
    |   ├── hybrid.py                # Score fusion and deduplication
    |   └── reranker.py              # Cross-encoder reranking
    └── ui/
        └── streamlit_app.py         # Chat interface and session management
```

## Key modules

### `employee_chat_app.py`

Application entry point. Imports and starts the Streamlit UI.

### `application/logic.py`

Coordinates configuration, LLM selection, document loading, retrieval, reranking, chat history, and FAISS reset behavior.

### `ingestion/document_loader.py`

Loads TXT and PDF documents and splits them into overlapping chunks using a chunk size of 500 characters and an overlap of 100 characters by default.

### `retrieval/faiss.py`

Creates or loads the provider-specific FAISS index and uses OpenAI or Gemini embeddings.

### `retrieval/bm25.py`

Builds a sparse keyword index over document chunks using configurable BM25 parameters.

### `retrieval/hybrid.py`

Retrieves dense and sparse candidates, normalizes scores, removes duplicate chunks, and combines results using configured weights.

### `retrieval/reranker.py`

Uses `cross-encoder/ms-marco-MiniLM-L6-v2` to score and rank `(query, chunk)` pairs.

### `generation/citations.py`

Uses TF-IDF cosine similarity to match answer sentences with the reranked source chunks and appends matching filenames under `Sources`.

### `ui/streamlit_app.py`

Provides the chat interface, chat session controls, memory toggle, provider status, answer display, and index reset controls.

## Configuration

Main settings are stored in `config.yaml`.

| Section | Purpose |
|---------|---------|
| `llm` | Provider, model, and temperature |
| `embedding` | OpenAI and Gemini embedding models |
| `vectordb` | FAISS index directories |
| `retrieval` | Base retrieval settings |
| `hybrid` | Semantic/sparse candidate counts and weights |
| `bm25` | BM25 ranking parameters |
| `reranking` | Candidate count and cross-encoder model |

Default hybrid settings combine semantic and sparse retrieval:

```yaml
hybrid:
  k_semantic: 30
  k_sparse: 30
  weights: [0.6, 0.4]
  normalize: true
```

Default reranking settings retrieve 30 candidates and retain the final 5:

```yaml
reranking:
  initial_k: 30
  final_k: 5
```

Grounding instructions are currently defined in application code, and citation
similarity settings use code defaults rather than separate `citations` or
`hallucination` sections in `config.yaml`.

## Chat features

### Multiple chat sessions

Use **New Chat** in the sidebar to create an independent chat session. The active session can be changed with the session selector.

### Conversation memory

The **Enable Memory** toggle controls whether previous messages are included when resolving follow-up questions and generating answers.

Example:

```text
User: How many days of annual leave do employees receive?
User: How are unused days handled?
```

When memory is enabled, the second question can be rewritten as a standalone search query before retrieval.

### Reset chat

**Reset chat** clears messages and conversation history for the active session.

### Reset FAISS index

**Reset FAISS index** deletes the active provider's local index and rebuilds it from the source documents on the next initialization.

Use this after changing policy documents, embeddings, or the embedding provider.

## Example prompts

- How many days of annual leave do employees receive?
- What is the company's sick leave policy?
- How should an employee request remote work?
- What documents are required for a leave request?
- Explain the employee policy for parental leave.
- What happens to unused paid leave at the end of the year?

### BM25-friendly examples

For BM25 searches against `leave_policy.txt`, use the leave names, abbreviations,
and rule terms as they appear in the document:

- How many casual leave (CL) days are available per year, and can they be carried forward?
- What is the earned/privilege leave (EL/PL) entitlement and carry-forward limit?
- When can unused earned leave be encashed?
- How many sick leave (SL) days may be carried forward?
- What is the comp-off entitlement, and when must it be used?
- What documents are required for study/examination leave?
- How does the sandwich rule affect leave over weekends or public holidays?
- Who approves leave requests of more than 10 days?

Useful leave-policy keywords include **casual leave (CL)**, **earned/privilege
leave (EL/PL)**, **sick leave (SL)**, **carry forward**, **encashment**,
**pro-rata**, **maternity leave**, **paternity leave**, **bereavement leave**,
**comp-off**, **loss of pay (LOP)**, **study/examination leave**, **floating
holidays**, **medical certificate**, **sandwich rule**, **HR portal**, and
**notice period**.

Matching these document-specific terms can help BM25 retrieve relevant chunks.
There is no BM25-only mode: non-greeting questions use hybrid FAISS and BM25
retrieval before reranking.

## Grounding behavior

The application instructs the LLM to answer only using the provided context and conversation history. If the answer is not present, it responds: “I couldn't find this information in the available documents.”

The citation engine compares answer sentences with retrieved chunks using
TF-IDF cosine similarity and appends matching filenames under `Sources`.
This is document-level attribution, not a guarantee that every answer claim is
fully supported by the cited document. Review the original policy for important
or legal decisions. A source list is omitted if there are no retrieved
documents or no sentence matches a source above the similarity threshold.

## Error handling

- If the policy-document folder is missing, ingestion raises a clear
  `FileNotFoundError`.
- If RAG initialization fails, the Streamlit UI reports the error and stops
  initialization instead of continuing without a working index or model.
- If follow-up query rewriting fails, the UI shows a warning and searches
  using the original question.
- If retrieval, reranking, answer generation, or citation generation fails,
  the UI displays an error response.

Errors may include provider or environment details. Do not share screenshots
or logs containing secrets, and never commit API keys in `.env`.

## Troubleshooting

### Missing API key

Confirm that the matching environment variable is present in `.env`:

```text
OPENAI_API_KEY=...
GOOGLE_API_KEY=...
```

### FAISS index is missing or stale

Use **Reset FAISS index** in the sidebar, or manually delete the active index folder and restart the app.

### Provider mismatch

The OpenAI and Gemini providers use different embedding dimensions. The app maintains separate FAISS directories so switching providers does not mix incompatible indexes.

### Policy files are not retrieved

Confirm that files are placed in `data/raw/employee_policies/` and use supported `.txt` or `.pdf` formats.

### Cross-encoder is slow

The reranker loads a SentenceTransformer model and scores `(query, document)` pairs for the configured candidate pool. Reduce `reranking.initial_k` or use faster hardware if startup or retrieval is slow.

### Initialization or model errors

Check that the configured provider is `openai` or `gemini`, that its API key is
set in `.env`, that the policy folder exists and contains supported documents,
and that the embedding/reranker models can be downloaded or loaded. The
Streamlit page displays an error when initialization fails.

## Notes

This project is designed as a local, modular RAG learning and demonstration application. It provides source-grounded answers and an inspectable retrieval pipeline. Policy documents and generated vector indexes remain in the project workspace, but document text is sent to the configured embedding and LLM providers as needed.

## Tests

Run the complete test suite from the project root:

```bash
python -m pytest -q
```

## Known limitations

- Chat history is held in Streamlit session state and is not persisted across
  application restarts.
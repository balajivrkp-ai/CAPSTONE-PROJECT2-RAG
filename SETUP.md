# Project Setup

This guide covers installing and running the Employee Knowledge Assistant
locally. Run commands from the repository root.

## Prerequisites

- Python 3.11 or later
- `pip`
- An API key for one supported provider: OpenAI or Google Gemini

The app uses the configured provider for both chat generation and embeddings.
The first run downloads the cross-encoder model and creates a local FAISS
index if one does not already exist. This requires network access. Creating
the index sends document chunks to the selected provider's embedding API and
may incur API charges. Queries are also sent to the configured LLM provider.
Only use policy documents that you are authorized to send to that provider.

## Create a virtual environment

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configure the API key

Copy the example environment file into a local `.env` file:

```bash
cp .env.example .env
```

On Windows PowerShell, use:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set the key for the provider selected in `config.yaml`:

```dotenv
OPENAI_API_KEY=your-openai-api-key
```

or:

```dotenv
GOOGLE_API_KEY=your-gemini-api-key
```

Keep real API keys private; do not commit `.env` or paste a real key into
project documentation.

## Select the provider

Edit `config.yaml` and set `llm.provider` to `openai` or `gemini`. The
corresponding model names are configured under `model_openai` and
`model_gemini`. The same provider setting also selects the embedding model and
provider-specific FAISS index. Changing `LLM_PROVIDER` in `.env` does not
select the provider; the application reads this setting from `config.yaml`.

## Add policy documents

The repository includes sample policy documents in
`data/raw/employee_policies/`. Add or replace documents in that directory.
Supported formats are `.txt` and `.pdf`.

The app builds a provider-specific FAISS index under
`data/embeddings/faiss_employee_policies_openai/` or
`data/embeddings/faiss_employee_policies_gemini/` when one does not exist.
Use **Reset FAISS index** in the app after changing documents so the index
can be rebuilt.

## Start the application

With the virtual environment activated, run:

```bash
streamlit run employee_chat_app.py
```

Open the local URL printed by Streamlit, typically
`http://localhost:8501`. Stop the app with `Ctrl+C`.

## Run tests

```bash
python -m pytest -q
```

## Optional: run the Jupyter walkthrough

The notebook walkthrough is optional. To install Jupyter and the widget
support for notebook progress bars in the active environment:

```bash
python -m pip install jupyter ipywidgets
jupyter notebook Employee_Knowledge_Assistant_RAG_Walkthrough.ipynb
```

Select the active virtual environment's Python kernel. Some notebook cells
call the configured model provider and may incur API charges.

## Troubleshooting

- **Missing API key:** confirm `.env` is in the repository root and contains
  the key matching `llm.provider` in `config.yaml`.
- **Policy files are not found:** confirm the documents are in
  `data/raw/employee_policies/` and use `.txt` or `.pdf`.
- **Provider changed or documents updated:** use **Reset FAISS index** to
  rebuild the active provider's local index.
- **Model download or initialization errors:** confirm network access is
  available for the configured provider and cross-encoder model.

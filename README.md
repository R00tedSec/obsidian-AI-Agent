# Obsidian Multi-Agent Assistant (Google ADK + MCP)

A multi-agent assistant built with [Google ADK](https://google.github.io/adk-docs/) that connects to **Obsidian** over **MCP** to answer vault questions, manage notes and folders with full Obsidian MCP control (asking confirmation before destructive actions), and turn raw meeting transcripts (`.vtt`, `.txt`, or pasted text) into structured, fact-checked meeting notes in `Reuniones/`. Supports both local OpenAI-compatible models (**Strata**) and **Google Gemini**.

## How It Works

```mermaid
flowchart TD
    U["User / Transcript (.vtt, .txt)"] --> R["obsidian_assistant<br/>(Root Agent · read-only MCP)"]
    R -- "Vault Q&A" --> A["Answers directly citing [[Notes]]"]
    R -- "Create / Edit / Organize -> transfer_to_agent" --> M["vault_manager<br/>(Full Obsidian MCP · confirm before delete/overwrite/move)"]
    R -- "Transcript -> transfer_to_agent" --> P["transcript_pipeline (SequentialAgent)"]
    P --> S1["1. transcript_extractor<br/>(no tools) -> extracted_meeting"]
    S1 --> S2["2. note_composer<br/>(read-only MCP) -> composed_note"]
    S2 --> S3["3. vault_publisher<br/>(write MCP) -> Reuniones/"]
```

- **Why `transfer_to_agent` instead of `AgentTool`:** Transferring to `transcript_pipeline` or `vault_manager` shares the conversation state directly without forcing the root LLM to re-emit long transcripts or multi-turn confirmations inside JSON tool arguments.
- **Deterministic transcript pipeline (`SequentialAgent`):** Every meeting transcript always runs the exact same 3 steps in order via `output_key` state passing.
- **Full vault control with safety guardrails:** `vault_manager` unlocks the entire Obsidian MCP toolset (`tool_filter=None`) so it can create folders and batches of `.md` notes, edit/append/patch notes, move/rename, and delete—while always asking for explicit confirmation before deleting, overwriting, moving/renaming, or bulk-modifying existing notes.

## Agents

Defined in [obsidian_agent/agent.py](obsidian_agent/agent.py):

| Agent | MCP Access | Responsibilities |
|---|---|---|
| **`obsidian_assistant`** *(root)* | Read-only (7 tools) | Answers vault questions directly; routes meeting transcripts to `transcript_pipeline` and vault changes to `vault_manager`. |
| **`vault_manager`** | Full Obsidian MCP toolset | Creates folders and multi-note structures, edits/appends/patches notes, moves/renames, and deletes (always confirms destructive actions first). |
| **`transcript_extractor`** *(Step 1)* | None | Extracts title, date, attendees, summary, decisions, blockers, and action items from raw transcript text without fabricating facts. |
| **`note_composer`** *(Step 2)* | Read-only (7 tools) | Reads `Plantillas/Reunión.md`, verifies people/projects/`#tags` in the vault, adds only real `[[wikilinks]]`, and drafts the Markdown note. |
| **`vault_publisher`** *(Step 3)* | Minimal write (`vault_list`, `vault_write`) | Checks for name collisions in `Reuniones/`, saves the note without overwriting existing files, and returns a summary. |

## Prerequisites

- **Runtime:** Docker + Docker Compose on Linux (`network_mode: host` reaches localhost services), or Python 3.13+ locally.
- **Obsidian:** Open with the **Local REST API with MCP** community plugin enabled on `127.0.0.1:27123` (`/mcp` endpoint) and its 64-char hex API key.
- **LLM (at least one):**
  - `LLM_PROVIDER=local`: OpenAI-compatible server (e.g., Strata at `http://127.0.0.1:8080/v1`) running a tool-calling model (`qwen4-35b-a3b-compact`).
  - `LLM_PROVIDER=gemini`: `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey).

## Quick Start

### 1. Configure `.env`

```bash
cp .env.example .env
# Set OBSIDIAN_APP_MCP_TOKEN and choose LLM_PROVIDER=local or gemini
```

### 2. Run with Docker

```bash
docker compose up -d --build
```

Use any interface:

```bash
# Interactive multi-turn Rich CLI (supports /file, /reset, /help, /exit & confirmations)
docker compose exec -it agent python run.py

# Process a Teams/Meet/Zoom .vtt or .txt transcript via stdin
docker compose exec -T agent python run.py < meeting.vtt

# Single-shot vault Q&A or vault command from CLI
docker compose exec agent python run.py "What projects are currently blocked?"

# Web UI (with full pipeline traces) -> http://127.0.0.1:8000 (select "obsidian_agent")

# ADK built-in interactive terminal chat
docker compose exec agent adk run obsidian_agent
```

Switch between **Strata** and **Gemini** by changing `LLM_PROVIDER` in `.env` and running:

```bash
docker compose up -d --force-recreate agent
```

### 3. Run Locally (without Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py                                # interactive multi-turn CLI chat
python run.py -i "Create folder Ideas/..."   # interactive chat starting with a prompt
python run.py -f meeting.vtt                 # clean VTT/TXT & create meeting note
python run.py "What tasks does Ana have?"    # single-shot vault Q&A
adk web                                      # http://127.0.0.1:8000
```

## Project Layout

```
obsidian_agent/agent.py   # Root agent, vault_manager, SequentialAgent pipeline, MCP & model selector
run.py                    # Interactive & single-shot Rich CLI with .vtt/.txt cleaner and stage trace
compose.yaml, Dockerfile  # Container setup (Python 3.13 + ADK + LiteLLM + MCP + Rich)
.env.example, .gitignore  # Configuration example and secret protection (.env, **/.obsidian/)
vault/                    # Sample Markdown vault
```

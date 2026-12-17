# Obsidian Multi-Agent Assistant (Google ADK + MCP)

A two-agent AI assistant built with [Google ADK](https://google.github.io/adk-docs/) that connects to your **Obsidian** vault over **MCP (Model Context Protocol)**. It queries notes, drafts documentation, and fact-checks content against your vault before writing. Supports both local OpenAI-compatible models (**Strata**) and **Google Gemini**.

## How It Works

```mermaid
flowchart LR
    U[User] --> A1["obsidian_work_assistant<br/>(Root Agent)"]
    A1 -- "Draft review (AgentTool)" --> A2["text_reviewer<br/>(Read-Only Reviewer)"]
    A1 -- "MCP (20 tools)" --> OB["Obsidian Desktop<br/>Local REST API with MCP<br/>127.0.0.1:27123/mcp"]
    A2 -- "Filtered MCP (7 read-only tools)" --> OB
    A1 & A2 -. "LLM_PROVIDER=local | gemini" .-> LLM["Strata (:8080/v1)<br/>or Google Gemini"]
```

1. **Query via MCP:** The root agent calls Obsidian's MCP server (`vault_list`, `search_simple`, `vault_read`, `active_file_get_path`, etc.) instead of accessing disk directly.
2. **Pre-write review:** Before any `vault_write`, `vault_append`, or `vault_patch`, the root agent sends the draft to `text_reviewer` via `AgentTool`.
3. **Fact-check & save:** `text_reviewer` verifies facts and `[[wikilinks]]` against real notes (flagging missing details as `[to be confirmed]`), cleans up the Markdown, and returns the final text for the root agent to save.

## Agents

Defined in [obsidian_agent/agent.py](obsidian_agent/agent.py):

| Agent | MCP Access | Responsibilities |
|---|---|---|
| **`obsidian_work_assistant`** *(root)* | Full (20 tools) | Handles user requests, searches/reads notes, drafts content using templates, delegates review to `text_reviewer`, and saves approved notes. |
| **`text_reviewer`** *(`AgentTool`)* | Read-only (7 tools: `vault_list`, `vault_read`, `search_simple`, `search_query`, `active_file_get_path`, `tag_list`, `vault_get_document_map`) | Verifies projects, people, dates, tasks, and `[[wikilinks]]` against the real vault; enforces clean Markdown structure; cannot modify files. |

## Prerequisites

- **Runtime:** Docker + Docker Compose on Linux (uses `network_mode: host` to reach localhost services), or Python 3.13+ for local runs.
- **Obsidian:** Desktop app open with the **Local REST API with MCP** community plugin enabled on `127.0.0.1:27123` (`/mcp` endpoint) and its 64-char hex API key.
- **LLM (at least one):**
  - `LLM_PROVIDER=local`: OpenAI-compatible server (e.g., Strata at `http://127.0.0.1:8080/v1`) running a tool-calling model (`qwen4-35b-a3b-compact`).
  - `LLM_PROVIDER=gemini`: `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey).

## Quick Start

### 1. Configure `.env`

```bash
cp .env.example .env
# Edit .env with your OBSIDIAN_APP_MCP_TOKEN and LLM settings
```

### 2. Run with Docker

```bash
docker compose up -d --build
```

Use any of the three interfaces:

```bash
# Web UI (with traces/events) -> http://127.0.0.1:8000 (select "obsidian_agent")

# One-shot CLI (prints every MCP and reviewer call)
docker compose exec agent python run.py "What projects are currently blocked?"

# Interactive terminal chat
docker compose exec agent adk run obsidian_agent
```

To switch between **Strata** and **Gemini**, set `LLM_PROVIDER=local` or `LLM_PROVIDER=gemini` in `.env` and run:

```bash
docker compose up -d --force-recreate agent
```

### 3. Run Locally (without Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

adk web                                      # http://127.0.0.1:8000
adk run obsidian_agent                       # interactive CLI
python run.py "List my open project tasks"   # one-shot CLI
```

## Project Layout

```
obsidian_agent/agent.py   # Agents, MCP connections, and local/Gemini model selector
run.py                    # Programmatic runner printing MCP and reviewer calls
compose.yaml, Dockerfile  # Container setup (Python 3.13 + ADK + LiteLLM + MCP)
.env.example, .gitignore  # Configuration template and secret protection (.env, **/.obsidian/)
vault/                    # Sample Markdown vault
```

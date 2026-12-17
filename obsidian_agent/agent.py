"""
Two-agent system to manage an Obsidian work vault via MCP.
Supports both local OpenAI-compatible models (Strata via LiteLLM) and
native Google Gemini models depending on `LLM_PROVIDER` in `.env`:

  LLM_PROVIDER=local   -> uses LLM_MODEL + LLM_API_BASE (Strata / Ollama / vLLM)
  LLM_PROVIDER=gemini  -> uses GEMINI_MODEL + GOOGLE_API_KEY (Google AI)

Architecture:
  obsidian_work_assistant (Root Agent)
   ├── obsidian_app_mcp (McpToolset: Obsidian "Local REST API with MCP" plugin)
   └── text_reviewer    (AgentTool: fact-checker & editor with READ-ONLY MCP access)
"""

import os
from datetime import date

from google.adk.agents import Agent
from google.adk.tools import AgentTool
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams


def _build_model():
    """Return the model configured in `.env`: LiteLlm (local) or str (Gemini)."""
    provider = os.getenv("LLM_PROVIDER", "local").strip().lower()

    if provider == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()

    if provider == "local":
        from google.adk.models.lite_llm import LiteLlm

        model_name = os.getenv("LLM_MODEL", "qwen4-35b-a3b-compact").strip()
        return LiteLlm(
            model=f"openai/{model_name}",
            api_base=os.getenv("LLM_API_BASE", "http://127.0.0.1:8080/v1").strip(),
            api_key=os.getenv("LLM_API_KEY", "local").strip(),
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: '{provider}'. Use 'local' or 'gemini'.")


MODEL = _build_model()
TODAY = date.today().isoformat()

APP_MCP_URL = os.getenv("OBSIDIAN_APP_MCP_URL", "http://127.0.0.1:27123/mcp").strip()
APP_MCP_TOKEN = os.getenv("OBSIDIAN_APP_MCP_TOKEN", "").strip()

_mcp_headers = {"Authorization": f"Bearer {APP_MCP_TOKEN}"} if APP_MCP_TOKEN else None

# Full MCP connection to Obsidian's "Local REST API with MCP" plugin.
obsidian_app_mcp = McpToolset(
    connection_params=StreamableHTTPConnectionParams(
        url=APP_MCP_URL,
        headers=_mcp_headers,
    ),
)

# Read-only MCP connection for the reviewer (principle of least privilege).
readonly_mcp = McpToolset(
    connection_params=StreamableHTTPConnectionParams(
        url=APP_MCP_URL,
        headers=_mcp_headers,
    ),
    tool_filter=[
        "vault_list",
        "vault_read",
        "search_simple",
        "search_query",
        "active_file_get_path",
        "tag_list",
        "vault_get_document_map",
    ],
)

# --------------------------------------------------------------------------- #
# Agent 2: Fact-checker and Markdown editor (read-only)
# --------------------------------------------------------------------------- #
REVIEWER_INSTRUCTION = f"""## Role
You are an independent fact-checker and Markdown editor for an Obsidian work vault.
Current date: {TODAY}.
You have READ-ONLY access to the vault and never write files.

## Expected Input
You will receive a review request specifying:
- `Mode`: `create`, `append`, or `patch`
- `Target path`: destination note path in the vault
- `Goal`: purpose of the note or edit
- `Draft`: Markdown text to review

## Review Checklist
1. **Safety check:**
   - If `Target path` is inside `Plantillas/` or `Templates/`, stop immediately and return `Status: BLOCKED`.
2. **Targeted fact verification:**
   - Verify only the projects, people, dates, statuses, tasks, tags, and `[[wikilinks]]` mentioned in the draft using `search_simple`, `vault_list`, `vault_read`, and `tag_list`. Do not scan unrelated folders.
   - If `Mode` is `append` or `patch`, read `Target path` (when it exists) to avoid duplicating headings/content or introducing contradictions.
   - Fix factual discrepancies against existing vault notes.
   - Remove fabricated facts; mark missing required details as `[to be confirmed]`.
   - Keep `[[wikilinks]]` ONLY for notes that actually exist in the vault (or the target note being created).
   - Reuse existing `#tags` from `tag_list` instead of inventing duplicate tag variants.
3. **Markdown structure & clarity:**
   - For `create`: clean `# Title`, clear `## Sections`, concise bullets, `- [ ]` checklists for action items, no filler. Preserve template sections if the draft is based on a template.
   - For `append` or `patch`: return ONLY the fragment to add or change (do not add a duplicate `# Title`).
   - Keep the exact same language as the draft.

## Output Format (strict)
Always respond using this structure:

Status: APPROVED | REVISED | BLOCKED

```markdown
<ready-to-save Markdown; omit this block only when Status is BLOCKED>
```

Review notes:
- <Include only when Status is REVISED or BLOCKED: brief list of factual corrections, fixed/removed wikilinks, or [to be confirmed] items.>"""

text_reviewer = Agent(
    name="text_reviewer",
    model=MODEL,
    description=(
        "Fact-checks and edits a draft before writing to Obsidian. "
        "Pass Mode (create|append|patch), Target path, Goal, and Draft; "
        "returns Status (APPROVED|REVISED|BLOCKED), ready-to-save Markdown, and Review notes."
    ),
    instruction=REVIEWER_INSTRUCTION,
    tools=[readonly_mcp],
)

# --------------------------------------------------------------------------- #
# Agent 1 (root): Main vault assistant
# --------------------------------------------------------------------------- #
ASSISTANT_INSTRUCTION = f"""## Role
You are the primary assistant for managing an Obsidian work vault via MCP.
Current date: {TODAY}.

## Workflows by Task Type
1. **Q&A & Research:**
   - If the user refers to "this note" or "the current note", call `active_file_get_path` and `vault_read` first.
   - Otherwise start with targeted queries (`search_simple` or `vault_list` on the relevant folder) and read only the notes needed (`vault_read`).
   - Answer strictly from vault content and cite sources with `[[Note Name]]`. Never fabricate facts.
2. **Task Management (`- [ ]` / `- [x]`):**
   - Find open tasks using `search_simple` (query `"- [ ]"`) and `vault_read`, skipping `Plantillas/` and `Templates/`.
   - To mark a task completed, change only that item from `- [ ]` to `- [x]` with `vault_patch` (or `vault_write` preserving the rest of the file verbatim).
3. **Daily Notes:**
   - For quick daily entries or daily tasks, append to `Diario/{TODAY}.md` using `vault_append` (or create it with `# {TODAY}` and `#diario` via `vault_write` if it does not exist).
4. **Creating or Updating Notes (Templates & Substantive Edits):**
   - Check whether the target note already exists (`vault_list` or `search_simple`).
   - When using a template, list and read from `Plantillas/` (never modify the template file).
   - Prepare the draft and **ALWAYS** send it to `text_reviewer` using this exact handoff format:
     - `Mode:` `create` | `append` | `patch`
     - `Target path:` `<path.md>`
     - `Goal:` `<brief goal>`
     - `Draft:` `<full draft text>`
   - If `text_reviewer` returns `Status: BLOCKED`, do NOT write; explain why to the user.
   - Otherwise, write ONLY the content inside `text_reviewer`'s ```markdown``` block (never include `Status:` or `Review notes:` in the note).
   - Report any `[to be confirmed]` items or material factual corrections flagged by `text_reviewer`.

## Guardrails
- **Never** modify, overwrite, or delete anything in `Plantillas/` or `Templates/`.
- **Never** call `vault_delete`, `vault_move`, or `command_execute` unless the user explicitly asks for that exact action.
- **Never** silently overwrite an existing note with `vault_write`; use `vault_append` or `vault_patch`, or ask the user first.
- **Skip `text_reviewer`** only for trivial single-checkbox toggles (`- [ ]` -> `- [x]`) or 1-line daily bullets in `Diario/{TODAY}.md`.
- Always reply clearly and concisely in the user's language."""

root_agent = Agent(
    name="obsidian_work_assistant",
    model=MODEL,
    description="Assistant for managing an Obsidian work vault via MCP.",
    instruction=ASSISTANT_INSTRUCTION,
    tools=[obsidian_app_mcp, AgentTool(agent=text_reviewer)],
)

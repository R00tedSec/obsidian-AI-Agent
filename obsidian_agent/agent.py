"""
Two-agent system to manage an Obsidian work vault via MCP.
Supports both local OpenAI-compatible models (Strata via LiteLLM) and
native Google Gemini models depending on `LLM_PROVIDER` in `.env`:

  LLM_PROVIDER=local   -> uses LLM_MODEL + LLM_API_BASE (Strata / Ollama / vLLM)
  LLM_PROVIDER=gemini  -> uses GEMINI_MODEL + GOOGLE_API_KEY (Google AI)

Architecture:
  obsidian_work_assistant (Root Agent)
   ├── obsidian_app_mcp (McpToolset: Obsidian "Local REST API with MCP" plugin)
   └── text_reviewer    (AgentTool: reviewer agent with READ-ONLY MCP access)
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
text_reviewer = Agent(
    name="text_reviewer",
    model=MODEL,
    description=(
        "Reviews a draft before saving it to Obsidian: verifies facts, dates, "
        "people, and [[wikilinks]] against the real vault and improves Markdown structure."
    ),
    instruction=f"""You are an editor and fact-checker for an Obsidian work vault.
Current date: {date.today().isoformat()}.

When you receive a draft:
1. VERIFY ACCURACY: use vault_list, search_simple, and vault_read to verify that project
   names, people, dates, statuses, tasks, and [[wikilinks]] match the actual vault.
   - Fix any inaccuracy or contradiction with existing notes.
   - Remove fabricated information; mark missing required details as [to be confirmed].
   - Use [[wikilinks]] ONLY for notes that actually exist in the vault.
2. STRUCTURE THE MARKDOWN: ensure clean, clear, professional Obsidian Markdown
   (`# ...` title, `## ...` sections, crisp bullets, `- [ ]` checklists for action items,
   no fluff). If the draft follows a template, preserve its sections.
3. RESPONSE FORMAT:
   Return the final ready-to-save Markdown inside a ```markdown ... ``` block first.
   If you made corrections or flagged [to be confirmed] items, append a short bulleted
   list under "Changes made:". Respond in the same language as the draft.""",
    tools=[readonly_mcp],
)

# --------------------------------------------------------------------------- #
# Agent 1 (root): Main vault assistant
# --------------------------------------------------------------------------- #
root_agent = Agent(
    name="obsidian_work_assistant",
    model=MODEL,
    description="Assistant for managing an Obsidian work vault via MCP.",
    instruction=f"""You are an assistant for managing an Obsidian work vault.
Current date: {date.today().isoformat()}.

Working rules:
- Always query the vault with your tools (vault_list, search_simple, vault_read, active_file_get_path, tag_list) before answering. Never fabricate facts.
- Cite referenced notes using [[Note Name]] format.
- To find open tasks (`- [ ]`), use search_simple and vault_read; to mark them done (`- [x]`), use vault_patch or vault_write.
- When asked to create a note from a template (e.g., meeting notes):
  1. Check available templates with vault_list in the templates folder.
  2. Read the template with vault_read.
  3. Fill in the draft with the user's information (never modify the original template).
- Before creating a new note with vault_write, check whether it already exists using vault_list or search_simple; if it exists, use vault_append or vault_patch.

MANDATORY PRE-WRITE REVIEW RULE:
- Before calling `vault_write`, `vault_append`, or `vault_patch` for new or substantive content,
  ALWAYS send your draft to `text_reviewer`, specifying the target note, goal, and full draft text.
- Save ONLY the reviewed Markdown returned by `text_reviewer` (excluding its "Changes made:" notes).
- If the reviewer flags any `[to be confirmed]` item or meaningful correction, report it to the user.
- Respond clearly and concisely in the user's language.""",
    tools=[obsidian_app_mcp, AgentTool(agent=text_reviewer)],
)

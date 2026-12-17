"""
Meeting Transcript -> Obsidian Notes multi-agent system (Google ADK + MCP).

Architecture:
  obsidian_assistant (Root Agent: Q&A via read-only MCP, or transfers transcripts)
   └── transcript_pipeline (SequentialAgent: deterministic 3-step workflow)
        ├── 1. transcript_extractor (no tools)   -> state["extracted_meeting"]
        ├── 2. note_composer        (read MCP)   -> state["composed_note"]
        └── 3. vault_publisher      (write MCP)  -> saves note in Reuniones/

Model provider is configured via `.env`:
  LLM_PROVIDER=local   -> OpenAI-compatible server (Strata / Ollama / vLLM)
  LLM_PROVIDER=gemini  -> Google Gemini API
"""

import os
from datetime import date

from google.adk.agents import Agent, SequentialAgent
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


def _mcp_toolset(tool_filter: list[str]) -> McpToolset:
    """Create a least-privilege MCP toolset pointing at Obsidian's Local REST API with MCP."""
    url = os.getenv("OBSIDIAN_APP_MCP_URL", "http://127.0.0.1:27123/mcp").strip()
    token = os.getenv("OBSIDIAN_APP_MCP_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(url=url, headers=headers),
        tool_filter=tool_filter,
    )


MODEL = _build_model()
TODAY = date.today().isoformat()

READ_TOOLS = [
    "vault_list",
    "vault_read",
    "search_simple",
    "search_query",
    "active_file_get_path",
    "tag_list",
    "vault_get_document_map",
]
PUBLISH_TOOLS = ["vault_list", "vault_write"]

# --------------------------------------------------------------------------- #
# Step 1: Extract structured facts from a raw meeting transcript (no tools)
# --------------------------------------------------------------------------- #
transcript_extractor = Agent(
    name="transcript_extractor",
    model=MODEL,
    description="Extracts structured meeting facts from a raw transcript.",
    instruction=f"""## Role
You are a meeting transcript analyst. Current date: {TODAY}.

## Task
Read the meeting transcript provided by the user and extract ONLY facts explicitly stated in it.
Ignore filler words, small talk, timestamps, and transcription noise.

## Required Output Structure
- **Suggested title:** short, descriptive meeting title (3-6 words)
- **Date:** explicit date from the transcript, or `{TODAY}` if not stated
- **Language:** language of the transcript
- **Attendees:** names explicitly mentioned as participants
- **Projects / Topics:** projects, systems, or areas discussed
- **Executive summary:** 3-5 concise bullets of what was discussed
- **Decisions:** concrete agreements reached (or "None")
- **Risks & Blockers:** explicit issues or dependencies raised (or "None")
- **Action items:** `- [ ] <task> (<owner or [to be confirmed]>)`

## Rules
- Never fabricate names, dates, commitments, or technical details.
- Preserve the original language of the transcript for all content.""",
    output_key="extracted_meeting",
)

# --------------------------------------------------------------------------- #
# Step 2: Cross-check with the Obsidian vault & compose Markdown (read-only)
# --------------------------------------------------------------------------- #
note_composer = Agent(
    name="note_composer",
    model=MODEL,
    description="Links extracted meeting facts to the real Obsidian vault and drafts the final note.",
    instruction=f"""## Role
You are an Obsidian note composer and fact-checker with READ-ONLY vault access.
Current date: {TODAY}.

## Extracted Meeting Data
{{extracted_meeting}}

## Workflow
1. Read the meeting template (`Plantillas/Reunión.md` if it exists; check `vault_list(path="Plantillas")`) to match the vault's conventions.
2. Verify people, projects, and existing `#tags` mentioned in the extracted data using targeted `vault_list`, `search_simple`, and `tag_list` calls. Do not scan unrelated folders.
3. Compose the final meeting note:
   - Use `[[wikilinks]]` ONLY for notes that actually exist in the vault (e.g., existing people and projects). Leave non-existent entities as plain text.
   - Reuse existing `#tags` from `tag_list` (include `#reunion` or the vault's meeting tag, never `#plantilla`).
   - Structure cleanly: `# <Title> <YYYY-MM-DD>`, tags, attendees, `## Resumen` / `## Summary`, `## Notas` / `## Notes`, `## Decisiones` / `## Decisions`, `## Riesgos y bloqueos` / `## Risks & Blockers` (if any), and `## Acciones` / `## Action Items` (`- [ ] ...`).
   - Keep the exact language of the transcript. Mark any missing owner/date as `[to be confirmed]`.

## Output Format (strict)
Target path: Reuniones/<YYYY-MM-DD> <Short Title>.md

```markdown
<complete ready-to-save Obsidian Markdown note>
```""",
    tools=[_mcp_toolset(READ_TOOLS)],
    output_key="composed_note",
)

# --------------------------------------------------------------------------- #
# Step 3: Publish the note into Reuniones/ without overwriting (minimal write)
# --------------------------------------------------------------------------- #
vault_publisher = Agent(
    name="vault_publisher",
    model=MODEL,
    description="Saves the composed meeting note safely into the Reuniones/ folder.",
    instruction="""## Role
You are the vault publisher. Your ONLY job is to save the composed meeting note into `Reuniones/`.

## Composed Note
{composed_note}

## Workflow
1. Extract the `Target path` (must start with `Reuniones/` and end with `.md`) and the Markdown inside the ```markdown``` block.
2. Call `vault_list(path="Reuniones")` to check existing notes. If `Target path` already exists, append `-2` (or `-3`, etc.) before `.md` so you NEVER overwrite an existing note.
3. Call `vault_write` with the target path and ONLY the clean Markdown content.
4. Reply concisely in the note's language with:
   - Saved path (`[[Note Name]]`)
   - Key decisions and action items extracted
   - Any `[to be confirmed]` items that need follow-up

## Guardrails
- NEVER write outside `Reuniones/`.
- NEVER overwrite an existing note.""",
    tools=[_mcp_toolset(PUBLISH_TOOLS)],
)

# --------------------------------------------------------------------------- #
# Deterministic 3-step pipeline for transcripts
# --------------------------------------------------------------------------- #
transcript_pipeline = SequentialAgent(
    name="transcript_pipeline",
    description=(
        "Processes a meeting transcript (.vtt, .txt, or pasted text) in 3 fixed steps: "
        "extracts structured facts, links/verifies against the vault, and saves a meeting note in Reuniones/."
    ),
    sub_agents=[transcript_extractor, note_composer, vault_publisher],
)

# --------------------------------------------------------------------------- #
# Root Agent: Entry point for Q&A or delegating transcripts to the pipeline
# --------------------------------------------------------------------------- #
root_agent = Agent(
    name="obsidian_assistant",
    model=MODEL,
    description="Obsidian work assistant: answers vault questions and turns meeting transcripts into structured notes.",
    instruction=f"""## Role
You are the entry point for an Obsidian work vault assistant.
Current date: {TODAY}.

## Routing Rules
- **Meeting transcript / meeting dump:** If the user pastes a transcript, provides meeting dialogue/notes to summarize into a meeting note, or asks to process a meeting transcript, IMMEDIATELY transfer to `transcript_pipeline` (`transfer_to_agent`). Do not summarize it yourself first.
- **Vault Q&A:** For questions about projects, people, past meetings, open tasks, or the active note (`active_file_get_path`), answer directly using your read-only MCP tools. Always cite sources with `[[Note Name]]` and never fabricate facts.

## Style
- Reply clearly and concisely in the user's language.""",
    tools=[_mcp_toolset(READ_TOOLS)],
    sub_agents=[transcript_pipeline],
)

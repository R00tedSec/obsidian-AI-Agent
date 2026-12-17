"""
Run the agent from the terminal with Rich formatting and VTT/TXT transcript support.

Usage:
  python run.py "What projects are currently blocked?"
  python run.py --file meeting.vtt
  python run.py -f meeting.txt "Focus on architecture decisions"
  docker compose exec -T agent python run.py < meeting.vtt
"""

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

load_dotenv()
logging.getLogger().setLevel(logging.WARNING)

from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

from obsidian_agent.agent import MODEL, root_agent  # noqa: E402

console = Console()

TIMESTAMP_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}")
VOICE_TAG_RE = re.compile(r"<v\s+([^>]+)>(.*?)(?:</v>|$)", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")

STAGE_STYLES = {
    "obsidian_assistant": ("cyan", "Router / Q&A"),
    "transcript_extractor": ("yellow", "Step 1 · Extract Facts"),
    "note_composer": ("magenta", "Step 2 · Link & Compose"),
    "vault_publisher": ("green", "Step 3 · Publish to Reuniones/"),
}


def clean_transcript(raw: str, is_subtitle: bool = False) -> str:
    """Clean WebVTT/SRT timestamps and speaker tags into compact dialogue text."""
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").strip()
    looks_like_vtt = is_subtitle or text.startswith("WEBVTT") or bool(
        re.search(r"^\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->", text, re.MULTILINE)
    )
    if not looks_like_vtt:
        return text

    cleaned: list[str] = []
    skip_note = False
    for line in text.splitlines():
        s = line.strip()
        if not s:
            skip_note = False
            continue
        if s.startswith("WEBVTT") or s.startswith("Kind:") or s.startswith("Language:"):
            continue
        if s.startswith("NOTE"):
            skip_note = True
            continue
        if skip_note or s.isdigit() or TIMESTAMP_RE.match(s):
            continue

        voice = VOICE_TAG_RE.match(s)
        if voice:
            speaker = voice.group(1).strip()
            spoken = HTML_TAG_RE.sub("", voice.group(2)).strip()
            s = f"{speaker}: {spoken}" if spoken else ""
        else:
            s = HTML_TAG_RE.sub("", s).strip()

        if s and (not cleaned or cleaned[-1] != s):
            cleaned.append(s)

    return "\n".join(cleaned)


def _format_args(args: dict[str, Any]) -> str:
    if not args:
        return ""
    parts = []
    for k, v in args.items():
        val = str(v).replace("\n", " ").strip()
        if len(val) > 80:
            val = val[:77] + "..."
        parts.append(f"{k}={val!r}")
    return ", ".join(parts)


def _format_result(response: Any) -> tuple[bool, str]:
    """Extract readable text from an MCP or ADK tool response."""
    is_error = False
    if isinstance(response, dict):
        is_error = bool(response.get("isError"))
        if isinstance(response.get("content"), list):
            chunks = [c.get("text", "") for c in response["content"] if isinstance(c, dict) and c.get("text")]
            text = "\n".join(chunks)
        elif "result" in response:
            text = str(response["result"])
        else:
            text = str(response)
    else:
        text = str(response)

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if isinstance(parsed, dict) and len(parsed) == 1:
        key, val = next(iter(parsed.items()))
        if isinstance(val, list):
            items = ", ".join(str(x) for x in val[:5])
            extra = f" (+{len(val) - 5} more)" if len(val) > 5 else ""
            preview = f"{key}: {items}{extra}" if val else f"{key}: (empty)"
        else:
            preview = f"{key}: {val}"
    else:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        preview = " · ".join(lines[:3])
        if len(lines) > 3:
            preview += f" (+{len(lines) - 3} more lines)"

    if len(preview) > 180:
        preview = preview[:177] + "..."
    return is_error, preview or "(empty)"


async def main(prompt: str, header_preview: str) -> None:
    model_label = getattr(MODEL, "model", str(MODEL))
    console.print(
        Panel(
            header_preview,
            title="[bold cyan]User[/bold cyan]",
            subtitle=f"[dim]{model_label}[/dim]",
            border_style="cyan",
            padding=(0, 1),
        )
    )

    started = time.perf_counter()
    mcp_calls = 0
    current_author = None
    last_author = root_agent.name
    outputs_by_author: dict[str, list[str]] = {}

    async with InMemoryRunner(agent=root_agent, app_name="obsidian") as runner:
        session = await runner.session_service.create_session(app_name="obsidian", user_id="demo")
        message = types.Content(role="user", parts=[types.Part(text=prompt)])

        with console.status("[bold cyan]Thinking...[/bold cyan]", spinner="dots") as status:
            async for event in runner.run_async(user_id="demo", session_id=session.id, new_message=message):
                author = event.author or root_agent.name
                if author != current_author and author in STAGE_STYLES:
                    current_author = author
                    color, label = STAGE_STYLES[author]
                    console.print(Rule(f"[bold {color}]{label}[/bold {color}] [dim]({author})[/dim]", style=color))
                    status.update(f"[bold {color}]{label}...[/bold {color}]")

                for part in (event.content.parts if event.content else []):
                    if part.function_call:
                        name = part.function_call.name
                        args = _format_args(dict(part.function_call.args or {}))
                        is_transfer = name == "transfer_to_agent"
                        if not is_transfer:
                            mcp_calls += 1
                        badge = (
                            Text(" ROUTE ", style="bold white on dark_orange")
                            if is_transfer
                            else Text(" MCP ", style="bold white on blue")
                        )
                        line = Text()
                        line.append_text(badge)
                        line.append(f" {name}", style="bold yellow" if is_transfer else "bold blue")
                        if args:
                            line.append(f"({args})", style="dim")
                        console.print(line)
                        status.update(f"[bold blue]Running {name}...[/bold blue]")

                    elif part.function_response:
                        if part.function_response.name == "transfer_to_agent":
                            continue
                        is_error, preview = _format_result(part.function_response.response)
                        icon = "[bold red]✗[/bold red]" if is_error else "[bold green]✓[/bold green]"
                        console.print(f"  [dim]↳[/dim] {icon} [dim]{preview}[/dim]")
                        color, label = STAGE_STYLES.get(author, ("cyan", "Thinking"))
                        status.update(f"[bold {color}]{label}...[/bold {color}]")

                    elif part.text and not part.thought:
                        last_author = author
                        outputs_by_author.setdefault(author, []).append(part.text)
                        if author in ("transcript_extractor", "note_composer"):
                            lines = [ln for ln in part.text.strip().splitlines() if ln.strip()]
                            console.print(f"  [dim]✓ Produced {len(lines)} lines -> passed to next step[/dim]")

    elapsed = time.perf_counter() - started
    final_text = "\n\n".join(c.strip() for c in outputs_by_author.get(last_author, []) if c.strip()) or "(no response)"

    console.print()
    console.print(
        Panel(
            Markdown(final_text),
            title=f"[bold green]{last_author}[/bold green]",
            subtitle=f"[dim]{mcp_calls} MCP call{'s' if mcp_calls != 1 else ''} · {elapsed:.1f}s[/dim]",
            border_style="green",
            padding=(1, 2),
        )
    )
    console.print(Rule(style="dim"))


def parse_args() -> tuple[str, str]:
    parser = argparse.ArgumentParser(description="Obsidian transcript-to-notes agent CLI.")
    parser.add_argument("-f", "--file", type=Path, help="Path to a .vtt, .srt, .txt, or .md transcript file.")
    parser.add_argument("prompt", nargs="*", help="Question or extra instruction for the transcript.")
    args = parser.parse_args()

    extra = " ".join(args.prompt).strip()
    transcript = ""
    source_label = ""

    if args.file:
        if not args.file.is_file():
            console.print(f"[bold red]File not found:[/bold red] {args.file}")
            sys.exit(1)
        is_sub = args.file.suffix.lower() in {".vtt", ".srt"}
        transcript = clean_transcript(args.file.read_text(encoding="utf-8"), is_subtitle=is_sub)
        source_label = f"Transcript file: {args.file.name} ({len(transcript.splitlines())} lines)"
    elif not sys.stdin.isatty():
        piped = sys.stdin.read()
        if piped.strip():
            transcript = clean_transcript(piped)
            source_label = f"Transcript from stdin ({len(transcript.splitlines())} lines)"

    if transcript:
        header = f"{source_label}\n{extra}" if extra else source_label
        instruction = extra or "Process this meeting transcript and save a structured meeting note in Reuniones/."
        full_prompt = f"{instruction}\n\n---\nTRANSCRIPT:\n{transcript}"
        return full_prompt, header

    question = extra or "What projects are currently blocked and why?"
    return question, question


if __name__ == "__main__":
    prompt_text, preview_text = parse_args()
    asyncio.run(main(prompt_text, preview_text))

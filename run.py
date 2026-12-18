"""
Run the agent from the terminal with Rich formatting, interactive chat, and VTT/TXT transcript support.

Usage:
  python run.py                                  # interactive multi-turn CLI chat
  python run.py -i "Create a folder ..."         # start interactive chat with an initial prompt
  python run.py "What projects are blocked?"     # single-shot Q&A or vault command
  python run.py --file meeting.vtt               # single-shot transcript pipeline
  python run.py -f meeting.txt "Focus on..."     # transcript with extra instruction
  docker compose exec -T agent python run.py < meeting.vtt
"""

import argparse
import asyncio
import json
import logging
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any

try:
    import readline  # noqa: F401  (enables arrow keys & input history on Linux/macOS)
except ImportError:
    pass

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
    "vault_manager": ("bright_blue", "Vault Manager"),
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


def _load_transcript_file(file_path: Path, extra: str = "") -> tuple[str, str]:
    """Read and clean a transcript file into (full_prompt, header_preview)."""
    is_sub = file_path.suffix.lower() in {".vtt", ".srt"}
    transcript = clean_transcript(file_path.read_text(encoding="utf-8"), is_subtitle=is_sub)
    source_label = f"Transcript file: {file_path.name} ({len(transcript.splitlines())} lines)"
    header = f"{source_label}\n{extra}" if extra else source_label
    instruction = extra or "Process this meeting transcript and save a structured meeting note in Reuniones/."
    full_prompt = f"{instruction}\n\n---\nTRANSCRIPT:\n{transcript}"
    return full_prompt, header


async def run_turn(
    runner: InMemoryRunner,
    session_id: str,
    prompt: str,
    header_preview: str | None = None,
) -> None:
    """Execute one user turn against an active ADK session and render the trace."""
    model_label = getattr(MODEL, "model", str(MODEL))
    if header_preview is not None:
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
    message = types.Content(role="user", parts=[types.Part(text=prompt)])

    with console.status("[bold cyan]Thinking...[/bold cyan]", spinner="dots") as status:
        async for event in runner.run_async(user_id="demo", session_id=session_id, new_message=message):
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


async def run_single(prompt: str, header_preview: str) -> None:
    async with InMemoryRunner(agent=root_agent, app_name="obsidian") as runner:
        session = await runner.session_service.create_session(app_name="obsidian", user_id="demo")
        await run_turn(runner, session.id, prompt, header_preview)


async def run_interactive(initial_prompt: str | None = None, initial_header: str | None = None) -> None:
    model_label = getattr(MODEL, "model", str(MODEL))
    console.print(
        Panel(
            "Multi-turn Obsidian assistant (Q&A · Vault Manager · Transcript Pipeline)\n"
            "[dim]Commands: /file <path> [note] · /reset · /help · /exit[/dim]",
            title="[bold cyan]Obsidian Interactive CLI[/bold cyan]",
            subtitle=f"[dim]{model_label}[/dim]",
            border_style="cyan",
            padding=(0, 1),
        )
    )

    async with InMemoryRunner(agent=root_agent, app_name="obsidian") as runner:
        session = await runner.session_service.create_session(app_name="obsidian", user_id="demo")

        if initial_prompt:
            await run_turn(runner, session.id, initial_prompt, initial_header)

        while True:
            try:
                user_input = (await asyncio.to_thread(console.input, "\n[bold cyan]You ❯[/bold cyan] ")).strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Bye![/dim]")
                break

            if not user_input:
                continue

            lower = user_input.lower()
            if lower in {"/exit", "/quit", "exit", "quit"}:
                console.print("[dim]Bye![/dim]")
                break

            if lower == "/help":
                console.print(
                    "[cyan]/file <path> [instruction][/cyan]  Process a .vtt/.srt/.txt/.md transcript\n"
                    "[cyan]/reset[/cyan]                      Start a fresh conversation session\n"
                    "[cyan]/exit[/cyan]                       Exit the CLI"
                )
                continue

            if lower in {"/reset", "/new"}:
                session = await runner.session_service.create_session(app_name="obsidian", user_id="demo")
                console.print("[dim]Started a new session.[/dim]")
                continue

            if lower.startswith("/file "):
                try:
                    tokens = shlex.split(user_input[6:].strip())
                except ValueError as exc:
                    console.print(f"[bold red]Invalid arguments:[/bold red] {exc}")
                    continue
                if not tokens:
                    console.print("[bold red]Usage:[/bold red] /file <path> [instruction]")
                    continue
                file_path = Path(tokens[0]).expanduser()
                if not file_path.is_file():
                    console.print(f"[bold red]File not found:[/bold red] {file_path}")
                    continue
                extra_instr = " ".join(tokens[1:]).strip()
                prompt_text, header_text = _load_transcript_file(file_path, extra_instr)
                await run_turn(runner, session.id, prompt_text, header_text)
                continue

            await run_turn(runner, session.id, user_input, header_preview=None)


def parse_args() -> tuple[bool, str | None, str | None]:
    parser = argparse.ArgumentParser(description="Obsidian multi-agent assistant & transcript CLI.")
    parser.add_argument("-i", "--chat", action="store_true", help="Start an interactive multi-turn CLI chat session.")
    parser.add_argument("-f", "--file", type=Path, help="Path to a .vtt, .srt, .txt, or .md transcript file.")
    parser.add_argument("prompt", nargs="*", help="Question, vault command, or extra instruction for the transcript.")
    args = parser.parse_args()

    extra = " ".join(args.prompt).strip()
    transcript = ""
    source_label = ""

    if args.file:
        if not args.file.is_file():
            console.print(f"[bold red]File not found:[/bold red] {args.file}")
            sys.exit(1)
        full_prompt, header = _load_transcript_file(args.file, extra)
        return args.chat, full_prompt, header

    if not sys.stdin.isatty():
        piped = sys.stdin.read()
        if piped.strip():
            transcript = clean_transcript(piped)
            source_label = f"Transcript from stdin ({len(transcript.splitlines())} lines)"
            header = f"{source_label}\n{extra}" if extra else source_label
            instruction = extra or "Process this meeting transcript and save a structured meeting note in Reuniones/."
            full_prompt = f"{instruction}\n\n---\nTRANSCRIPT:\n{transcript}"
            return False, full_prompt, header

    if extra:
        return args.chat, extra, extra

    if args.chat or sys.stdin.isatty():
        return True, None, None

    default_q = "What projects are currently blocked and why?"
    return False, default_q, default_q


if __name__ == "__main__":
    interactive, prompt_text, preview_text = parse_args()
    if interactive:
        asyncio.run(run_interactive(prompt_text, preview_text))
    else:
        assert prompt_text is not None and preview_text is not None
        asyncio.run(run_single(prompt_text, preview_text))

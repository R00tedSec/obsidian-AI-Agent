"""
Run the agent from the terminal with a visual step-by-step trace using Rich:
  - User prompt & active model header
  - Live spinner while waiting for the LLM / MCP / Reviewer Agent
  - Color-coded MCP and Reviewer Agent calls with readable previews
  - Final answer rendered as formatted Markdown with step/timing summary

Usage:  python run.py "What projects are currently blocked and why?"
"""

import asyncio
import json
import logging
import sys
import time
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
    """Extract clean readable text from an MCP or AgentTool response."""
    is_error = False
    text = ""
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


async def main(question: str) -> None:
    model_label = getattr(MODEL, "model", str(MODEL))
    console.print(
        Panel(
            question,
            title="[bold cyan]User[/bold cyan]",
            subtitle=f"[dim]{model_label}[/dim]",
            border_style="cyan",
            padding=(0, 1),
        )
    )

    started = time.perf_counter()
    tool_calls = 0
    reviewer_calls = 0
    final_chunks: list[str] = []

    async with InMemoryRunner(agent=root_agent, app_name="obsidian") as runner:
        session = await runner.session_service.create_session(app_name="obsidian", user_id="demo")
        message = types.Content(role="user", parts=[types.Part(text=question)])

        with console.status("[bold cyan]Thinking...[/bold cyan]", spinner="dots") as status:
            async for event in runner.run_async(user_id="demo", session_id=session.id, new_message=message):
                for part in (event.content.parts if event.content else []):
                    if part.function_call:
                        name = part.function_call.name
                        args = _format_args(dict(part.function_call.args or {}))
                        is_reviewer = name == "text_reviewer"
                        if is_reviewer:
                            reviewer_calls += 1
                            badge = Text(" REVIEWER ", style="bold white on magenta")
                            status.update("[bold magenta]Reviewing draft against vault...[/bold magenta]")
                        else:
                            tool_calls += 1
                            badge = Text(" MCP ", style="bold white on blue")
                            status.update(f"[bold blue]Running {name}...[/bold blue]")

                        line = Text()
                        line.append_text(badge)
                        line.append(f" {name}", style="bold magenta" if is_reviewer else "bold blue")
                        if args:
                            line.append(f"({args})", style="dim")
                        console.print(line)

                    elif part.function_response:
                        is_error, preview = _format_result(part.function_response.response)
                        icon = "[bold red]✗[/bold red]" if is_error else "[bold green]✓[/bold green]"
                        console.print(f"  [dim]↳[/dim] {icon} [dim]{preview}[/dim]")
                        status.update("[bold cyan]Thinking...[/bold cyan]")

                    elif part.text and not part.thought:
                        final_chunks.append(part.text)

    elapsed = time.perf_counter() - started
    answer = "\n\n".join(c.strip() for c in final_chunks if c.strip()) or "(no response)"

    stats = [f"{tool_calls} MCP call{'s' if tool_calls != 1 else ''}"]
    if reviewer_calls:
        stats.append(f"{reviewer_calls} review{'s' if reviewer_calls != 1 else ''}")
    stats.append(f"{elapsed:.1f}s")

    console.print()
    console.print(
        Panel(
            Markdown(answer),
            title=f"[bold green]{root_agent.name}[/bold green]",
            subtitle=f"[dim]{' · '.join(stats)}[/dim]",
            border_style="green",
            padding=(1, 2),
        )
    )
    console.print(Rule(style="dim"))


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What projects are currently blocked and why?"
    asyncio.run(main(question))

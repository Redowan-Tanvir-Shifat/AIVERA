"""Interactive Bilingual Text Console for A.I.V.E.R.A. (Day 6)."""

import asyncio
import json
import threading
import time
from typing import Any

import httpx
import uvicorn
import websockets
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aivera.core.app import create_app
from aivera.core.config import get_settings

console = Console()


def is_server_running(base_url: str) -> bool:
    """Return True if the headless FastAPI daemon is already reachable."""
    try:
        r = httpx.get(f"{base_url}/health", timeout=1.0)
        return r.status_code == 200
    except Exception:
        return False


def start_embedded_server(host: str, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    """Start headless FastAPI daemon in a background daemon thread for 1-command UX."""
    app = create_app()
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://{host}:{port}"
    for _ in range(40):
        if is_server_running(base_url):
            break
        time.sleep(0.15)
    return server, thread


def render_stats(base_url: str) -> None:
    """Fetch and display live Telemetry and Memory counts."""
    tel = httpx.get(f"{base_url}/telemetry/summary", timeout=3.0).json()
    mem = httpx.get(f"{base_url}/memory/stats", timeout=3.0).json()

    table = Table(title="A.I.V.E.R.A. Live Telemetry & Memory")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total LLM Calls", str(tel["total_calls"]))
    table.add_row("Avg Latency (ms)", str(tel["avg_latency_ms"]))
    table.add_row("Prompt Tokens", str(tel["total_prompt_tokens"]))
    table.add_row("Completion Tokens", str(tel["total_completion_tokens"]))
    table.add_row("Estimated Cost (USD)", f"${tel['total_estimated_cost_usd']:.4f}")
    table.add_row("Autonomy Audits", str(tel["total_audits"]))
    table.add_row("Stored SSD Memories", str(mem["total_memories"]))
    console.print(table)


def render_tools(base_url: str) -> None:
    """Fetch and display registered in-process FastMCP tools."""
    data = httpx.get(f"{base_url}/mcp/tools", timeout=3.0).json()
    table = Table(title="Registered FastMCP Tools")
    table.add_column("Tool", style="cyan")
    table.add_column("Autonomy", style="yellow")
    table.add_column("Description", style="white")
    for tool in data.get("tools", []):
        table.add_row(tool["name"], tool["autonomy_level"], tool["description"])
    console.print(table)


def run_compaction(base_url: str) -> None:
    """Trigger memory compaction and print the zero-bloat report."""
    rep = httpx.post(f"{base_url}/memory/compact", timeout=10.0).json()
    console.print(
        f"[green]Compaction complete ({rep['latency_ms']} ms):[/green] "
        f"removed {rep['removed_duplicates']} duplicate memories, "
        f"pruned {rep['pruned_cache_rows']} expired cache rows, "
        f"{rep['remaining_memories']} memories remaining."
    )


def render_learning(base_url: str) -> None:
    """Fetch and display Combined Banglish Learning Engine status & speed."""
    data = httpx.get(f"{base_url}/learning/stats", timeout=3.0).json()
    table = Table(title="Combined Banglish Learning Engine (4 Local Buckets)")
    table.add_column("Learning Bucket / Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("1. Verified Banglish Words & Phrases", str(data["verified_banglish_terms"]))
    table.add_row("   Candidate Slang (Waiting 2nd Use)", str(data["candidate_terms"]))
    table.add_row("2. Mistake & Correction Rules", str(data["learned_corrections"]))
    table.add_row("3. Golden Banglish FTS5 Examples", str(data["golden_fts_examples"]))
    table.add_row("   Fine-Tune Dataset (.jsonl rows)", str(data["jsonl_dataset_rows"]))
    table.add_row("4. Local CPU Classifier Updates", str(data["classifier_online_updates"]))
    table.add_row("Avg Local Pre-Process Speed", f"{data['avg_preprocess_ms']} ms")
    console.print(table)


def format_reply_panel(reply: dict[str, Any]) -> Panel:
    """Format a structured WebSocket reply for terminal display."""
    lang = str(reply.get("language", "en")).upper()
    model = reply.get("model", "unknown")
    latency = reply.get("latency_ms", 0.0)
    prep_ms = reply.get("preprocess_ms")
    prep_str = f" (local {prep_ms} ms)" if prep_ms is not None else ""
    tools = reply.get("tools_used") or []
    tools_str = f" | Tools: {', '.join(tools)}" if tools else ""
    subtitle = f"[{lang}] {model} | {latency} ms{prep_str}{tools_str}"

    body = str(reply.get("text", ""))
    if reply.get("confirmation_required"):
        body += "\n\n[bold yellow]Level 2 Confirmation Required:[/bold yellow] Type [bold]/confirm[/bold] to execute."

    return Panel(body, title="A.I.V.E.R.A.", subtitle=subtitle, border_style="cyan")


async def run_console(host: str, port: int) -> None:
    """Connect to /ws/console and run the interactive bilingual chat loop."""
    base_url = f"http://{host}:{port}"
    ws_url = f"ws://{host}:{port}/ws/console"

    console.print(
        Panel(
            "[bold cyan]A.I.V.E.R.A. Bilingual Console[/bold cyan]\n"
            "Type in [green]English[/green] or [green]Banglish[/green] "
            "(e.g. 'Amar favorite editor VS Code eta mone rakho').\n"
            "Commands: [yellow]/stats[/yellow]  [yellow]/learn[/yellow]  [yellow]/tools[/yellow]  "
            "[yellow]/compact[/yellow]  [yellow]/confirm[/yellow]  [yellow]/exit[/yellow]",
            border_style="blue",
        )
    )

    last_pending_command: str | None = None

    async with websockets.connect(ws_url, open_timeout=10) as ws:
        welcome_raw = await ws.recv()
        welcome = json.loads(welcome_raw)
        console.print(f"[dim]{welcome.get('message', 'Connected.')}[/dim]\n")

        while True:
            try:
                user_input = await asyncio.to_thread(console.input, "[bold green]You > [/bold green]")
            except (EOFError, KeyboardInterrupt):
                break

            text = user_input.strip()
            if not text:
                continue

            if text.lower() in ("/exit", "/quit", "exit", "quit"):
                break
            if text.lower() == "/stats":
                render_stats(base_url)
                continue
            if text.lower() == "/learn":
                render_learning(base_url)
                continue
            if text.lower() == "/tools":
                render_tools(base_url)
                continue
            if text.lower() == "/compact":
                run_compaction(base_url)
                continue

            payload: dict[str, Any]
            if text.lower() == "/confirm":
                if not last_pending_command:
                    console.print("[yellow]No pending Level 2 action to confirm.[/yellow]")
                    continue
                payload = {"text": last_pending_command, "confirmed": True}
                last_pending_command = None
            else:
                payload = {"text": text, "confirmed": False}

            await ws.send(json.dumps(payload))
            raw_reply = await ws.recv()
            reply = json.loads(raw_reply)

            if reply.get("type") == "error":
                console.print(f"[red]Error: {reply.get('message')}[/red]")
                continue

            if reply.get("confirmation_required"):
                last_pending_command = text

            console.print(format_reply_panel(reply))


def main() -> None:
    """CLI entrypoint: ensures headless server is up and opens the bilingual console."""
    settings = get_settings()
    base_url = f"http://{settings.aivera_host}:{settings.aivera_port}"

    server: uvicorn.Server | None = None
    if not is_server_running(base_url):
        console.print("[dim]Starting local A.I.V.E.R.A. headless core...[/dim]")
        server, _ = start_embedded_server(settings.aivera_host, settings.aivera_port)

    try:
        asyncio.run(run_console(settings.aivera_host, settings.aivera_port))
    finally:
        if server is not None:
            server.should_exit = True
        console.print("[dim]A.I.V.E.R.A. console closed.[/dim]")


if __name__ == "__main__":
    main()


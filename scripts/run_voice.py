"""Launch A.I.V.E.R.A. Full Voice-In / Voice-Out Assistant (Days 7-9)."""

import asyncio

from aivera.voice_loop import run_voice_assistant

if __name__ == "__main__":
    if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(run_voice_assistant())
    except KeyboardInterrupt:
        print("\nVoice assistant stopped.")


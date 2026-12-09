"""Step 3B verification tests: Custom Wake Phrase & PySide6 Futuristic HUD."""

import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aivera.core.config import Settings
from aivera.edge.biometrics import BiometricProfile, hash_passphrase
from aivera.ui.runner import AiveraHudController, matches_wake_phrase


def test_custom_wake_phrase_fuzzy_matching() -> None:
    assert matches_wake_phrase("AIVERA please wake up", "AIVERA please wake up")
    assert matches_wake_phrase("hey avera, please wake up!", "AIVERA please wake up")
    assert not matches_wake_phrase("Wake up please AIVERA", "AIVERA please wake up")
    assert not matches_wake_phrase("wake AIVERA", "AIVERA please wake up")
    assert not matches_wake_phrase("What is the weather today", "AIVERA please wake up")
    assert not matches_wake_phrase("Aivera", "AIVERA please wake up")


def test_hud_widget_instantiates_and_transitions_offscreen() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from aivera.ui.hud import AiveraHUD

    app = QApplication.instance() or QApplication([])
    hud = AiveraHUD()
    assert hud._badge.text() == "RESTRICTED · LOCKED"
    assert "#FF1744" in hud._card.styleSheet()

    hud._apply_state("listening", "VOICE+FACE ✓")
    assert "#00E5FF" in hud._card.styleSheet()
    hud._apply_state("thinking", "THINKING")
    hud._apply_state("denied", "ACCESS DENIED")
    assert "#FF1744" in hud._card.styleSheet()
    hud._append_message("You", "Akhn koita baje?", "local 1.2 ms")
    hud._append_message("A.I.V.E.R.A.", "Akhon 9:05 PM.", "[BANGLISH] qwen3.8-27b")
    assert hud._badge.text() == "ACCESS DENIED"
    assert hud._feed_layout.count() == 2
    hud.close()
    app.processEvents()


def test_wake_passphrase_and_sleep_are_voice_only(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from aivera.edge.biometrics import verify_passphrase_hash

    _ = QApplication.instance() or QApplication([])
    cfg = Settings(aivera_data_dir=tmp_path)
    cfg.ensure_dirs()
    salt, p_hash = hash_passphrase("AIVERA its me Redowan")
    BiometricProfile(
        owner_name="Redowan",
        wake_word="AIVERA please wake up",
        sleep_phrases=["ok aivera sleep now"],
        voice_embeddings=[],
        face_embeddings=[[1.0] + [0.0] * 255],
        passphrase_salt=salt,
        passphrase_hash=p_hash,
    ).save(cfg.models_dir / "biometric_profile.json")

    ctrl = AiveraHudController(settings=cfg)
    with patch.object(ctrl.tts, "speak", new=AsyncMock(return_value="ok")):
        # 1. Typed wake & typed passphrase MUST NOT unlock (voice-only security!)
        asyncio.run(ctrl._handle_hud_text_async("AIVERA please wake up"))
        assert not ctrl._awake
        asyncio.run(ctrl._handle_hud_text_async("AIVERA its me Redowan"))
        assert not ctrl._awake

        # 2. Spoken passphrase (even with Whisper phonetic variation) verifies cleanly
        assert verify_passphrase_hash("Avera, it's me Redwan.", salt, p_hash)
        decision = ctrl.gate.verify_wake(b"", None, spoken_text="AIVERA its me Redowan")
        assert decision.authorized

        # 3. Typed sleep command MUST NOT lock when awake (voice-only!), and partial sleep fails
        ctrl._awake = True
        asyncio.run(ctrl._handle_hud_text_async("Ok AIVERA sleep now"))
        assert ctrl._awake
        assert ctrl.gate.is_sleep_command("Okay, Avera, sleep now!")
        assert not ctrl.gate.is_sleep_command("AIVERA sleep")
        assert not ctrl.gate.is_sleep_command("sleep now")
        assert not verify_passphrase_hash("AIVERA its me", salt, p_hash)
    ctrl.hud.close()


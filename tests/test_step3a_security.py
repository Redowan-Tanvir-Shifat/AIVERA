"""Step 3A verification tests: Voice+Face Gate, Dark-Room Passphrase, Sleep Word & Lease."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from aivera.edge.audio import SAMPLE_RATE
from aivera.edge.biometrics import (
    BiometricProfile,
    FaceAnalyzer,
    SecurityGate,
    extract_voice_embedding,
    hash_passphrase,
)
from aivera.edge.camera import SingletonCameraBus


def _synthetic_voice(freq_hz: float = 180.0, duration_s: float = 0.5) -> bytes:
    t = np.linspace(0, duration_s, int(SAMPLE_RATE * duration_s), endpoint=False)
    sig = 0.4 * np.sin(2 * np.pi * freq_hz * t) + 0.2 * np.sin(2 * np.pi * (freq_hz * 2.1) * t)
    return (sig * 32767).astype(np.int16).tobytes()


def test_voice_face_and_unknown_face_rejection(tmp_path: Path) -> None:
    profile_path = tmp_path / "biometric_profile.json"
    owner_pcm = _synthetic_voice(180.0)
    owner_voice = extract_voice_embedding(owner_pcm)
    owner_face = [1.0] + [0.0] * 255
    stranger_face = [0.0, 1.0] + [0.0] * 254

    salt, p_hash = hash_passphrase("night owl protocol")
    BiometricProfile(
        owner_name="Tanvir",
        wake_word="hey_jarvis",
        sleep_phrases=["ghumao", "sleep"],
        voice_embeddings=[owner_voice],
        face_embeddings=[owner_face],
        passphrase_salt=salt,
        passphrase_hash=p_hash,
    ).save(profile_path)

    gate = SecurityGate(profile_path, face_analyzer=FaceAnalyzer())
    bright_frame = np.full((120, 120, 3), 180, dtype=np.uint8)

    # 1. Owner Voice + Owner Face -> Authorized + 15-min lease granted
    with patch.object(gate.face_analyzer, "detect_and_embed", return_value=(True, owner_face)):
        dec = gate.verify_wake(owner_pcm, bright_frame)
        assert dec.authorized
        assert dec.mode == "voice+face"
        assert gate.has_active_lease()

    # 2. Unknown Face -> Strictly denied and lease revoked!
    with patch.object(gate.face_analyzer, "detect_and_embed", return_value=(True, stranger_face)):
        dec_bad = gate.verify_wake(owner_pcm, bright_frame)
        assert not dec_bad.authorized
        assert dec_bad.mode == "denied_unknown_face"
        assert not gate.has_active_lease()


def test_dark_room_secret_passphrase_and_sleep_word(tmp_path: Path) -> None:
    profile_path = tmp_path / "biometric_profile.json"
    owner_pcm = _synthetic_voice(210.0)
    owner_voice = extract_voice_embedding(owner_pcm)
    owner_face = [1.0] + [0.0] * 255
    salt, p_hash = hash_passphrase("amar secret code 99")

    BiometricProfile(
        owner_name="Tanvir",
        sleep_phrases=["ghumao", "aivera sleep"],
        voice_embeddings=[owner_voice],
        face_embeddings=[owner_face],
        passphrase_salt=salt,
        passphrase_hash=p_hash,
    ).save(profile_path)

    gate = SecurityGate(profile_path, face_analyzer=FaceAnalyzer())
    dark_frame = np.full((120, 120, 3), 5, dtype=np.uint8)
    assert SingletonCameraBus.mean_brightness(dark_frame) < 38.0

    with patch.object(gate.face_analyzer, "detect_and_embed", return_value=(False, [])):
        # Wrong passphrase in dark room -> rejected
        dec_wrong = gate.verify_wake(owner_pcm, dark_frame, spoken_text="hello open up")
        assert not dec_wrong.authorized
        assert dec_wrong.dark_room

        # Correct secret passphrase WITH punctuation/Whisper variant -> authorized!
        dec_ok = gate.verify_wake(owner_pcm, dark_frame, spoken_text="Amar secret code, 99.")
        assert dec_ok.authorized
        assert dec_ok.mode == "dark_room_passphrase"

    # Sleep word check & lease revocation
    assert gate.is_sleep_command("Okay Aivera, ghumao")
    gate.revoke_lease()
    assert not gate.has_active_lease()


"""Interactive Owner Enrollment Wizard for Step 3A (Voice, Face, Wake/Sleep, Passphrase)."""

import time

import sounddevice as sd

from aivera.core.config import get_settings
from aivera.edge.audio import SAMPLE_RATE
from aivera.edge.biometrics import (
    DEFAULT_SLEEP_PHRASES,
    BiometricProfile,
    FaceAnalyzer,
    extract_voice_embedding,
    hash_passphrase,
)
from aivera.edge.camera import SingletonCameraBus


def main() -> None:
    settings = get_settings()
    profile_path = settings.models_dir / "biometric_profile.json"

    print("=== A.I.V.E.R.A. Identity & Wake/Sleep Enrollment ===")
    owner = input("Your name [Tanvir]: ").strip() or "Tanvir"
    wake_word = input("Wake-up model [hey_jarvis]: ").strip() or "hey_jarvis"
    sleep_word = input("Custom sleep word (added to defaults) [aivera sleep]: ").strip() or "aivera sleep"
    secret_phrase = input("Secret dark-room passphrase (only you know): ").strip()
    while len(secret_phrase) < 4:
        secret_phrase = input("Please enter at least 4 characters for your secret passphrase: ").strip()

    sleep_phrases = list(dict.fromkeys([sleep_word.lower(), *DEFAULT_SLEEP_PHRASES]))

    # 1. Voice Enrollment (3 short 2.5s samples)
    voice_embs: list[list[float]] = []
    print("\n--- Step 1: Voice Enrollment (3 short phrases) ---")
    for i in range(1, 4):
        input(f"Press ENTER and speak naturally for 2.5 seconds (Sample {i}/3)...")
        print("Recording...")
        rec = sd.rec(int(2.5 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
        sd.wait()
        emb = extract_voice_embedding(rec.tobytes(), SAMPLE_RATE)
        if emb:
            voice_embs.append(emb)
            print(f"Captured voice sample {i}/3.")

    # 2. Face Enrollment (3 webcam frames)
    cam = SingletonCameraBus()
    analyzer = FaceAnalyzer()
    face_embs: list[list[float]] = []
    print("\n--- Step 2: Face Enrollment (3 angles) ---")
    for i in range(1, 4):
        input(f"Look at your webcam and press ENTER (Snapshot {i}/3)...")
        frame = cam.capture_frame(max_age_s=0.0)
        found, emb = analyzer.detect_and_embed(frame)
        if found and emb:
            face_embs.append(emb)
            print(f"Captured face snapshot {i}/3.")
        else:
            print("No face detected on that snapshot—try brighter angle.")
        time.sleep(0.2)

    salt, p_hash = hash_passphrase(secret_phrase)
    profile = BiometricProfile(
        owner_name=owner,
        wake_word=wake_word,
        sleep_phrases=sleep_phrases,
        voice_embeddings=voice_embs,
        face_embeddings=face_embs,
        passphrase_salt=salt,
        passphrase_hash=p_hash,
    )
    profile.save(profile_path)
    print(f"\nSaved encrypted biometric profile to {profile_path}")
    print(f"Voice samples: {len(voice_embs)}, Face samples: {len(face_embs)}, Sleep phrases: {sleep_phrases}")


if __name__ == "__main__":
    main()


"""Interactive Day 7 Microphone, Wake-Word & VAD Test Script (with live meter)."""

import numpy as np
import sounddevice as sd

from aivera.edge.audio import CHUNK_SAMPLES, SAMPLE_RATE, CaptureConfig, WakeWordAudioHub


def main() -> None:
    default_in = sd.query_devices(kind="input")
    print(f"Active Input Mic: {default_in['name']}")

    hub = WakeWordAudioHub(config=CaptureConfig(wake_model="hey_jarvis", wake_threshold=0.25))
    # Pre-load ONNX model before opening stream
    hub._get_oww()

    print("Say 'Hey Jarvis' (threshold=0.25), then speak a sentence and pause 1.2s.")
    print("Live meter (Ctrl+C to quit):")

    max_frames = int((hub.config.max_utterance_s * SAMPLE_RATE) / CHUNK_SAMPLES)
    silence_limit = max(1, int((hub.config.silence_tail_s * SAMPLE_RATE) / CHUNK_SAMPLES))
    captured: list[np.ndarray] = []

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
    ) as stream:
        while True:
            data, _ = stream.read(CHUNK_SAMPLES)
            frame = data[:, 0]
            rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
            triggered, score = hub.check_wake_word(frame)
            print(f"\rMic RMS: {rms:6.1f} | Wake score: {score:.3f}", end="", flush=True)
            if triggered:
                print("\n[WAKE DETECTED!] Speak your command now...")
                break

        heard_speech = False
        silent_frames = 0
        for _ in range(max_frames):
            data, _ = stream.read(CHUNK_SAMPLES)
            frame = data[:, 0]
            captured.append(frame.copy())
            if hub.vad.is_speech(frame):
                heard_speech = True
                silent_frames = 0
            elif heard_speech:
                silent_frames += 1
                if silent_frames >= silence_limit:
                    break

    pcm = np.concatenate(captured).astype(np.int16)
    duration = len(pcm) / float(SAMPLE_RATE)
    print(f"[CAPTURED] {duration:.2f}s. Playing back...")
    sd.play(pcm, samplerate=SAMPLE_RATE)
    sd.wait()
    print("Done!")


if __name__ == "__main__":
    main()

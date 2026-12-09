"""Dual-Factor Biometric Security Gate + Dark-Room Passphrase + Session Lease (Step 3A)."""

import difflib
import hashlib
import hmac
import json
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.fftpack import dct

DEFAULT_SLEEP_PHRASES: tuple[str, ...] = (
    "sleep",
    "go to sleep",
    "aivera sleep",
    "ghumao",
    "lock screen",
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9:
        return vec
    return vec / norm


def cosine_similarity(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized embeddings."""
    va = _l2_normalize(np.asarray(a, dtype=np.float32))
    vb = _l2_normalize(np.asarray(b, dtype=np.float32))
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    return float(np.dot(va, vb))


def extract_voice_embedding(pcm_int16: bytes, sample_rate: int = 16_000) -> list[float]:
    """Extract a lightweight CPU spectral/cepstral speaker embedding (0 GB VRAM)."""
    samples = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32)
    if samples.size < 400:
        return []
    samples = samples / 32768.0
    # Pre-emphasis
    emphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])

    frame_len = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)
    if emphasized.size < frame_len:
        return []

    win = np.hamming(frame_len)
    n_fft = 512
    num_frames = 1 + (emphasized.size - frame_len) // hop
    frames = np.lib.stride_tricks.as_strided(
        emphasized,
        shape=(num_frames, frame_len),
        strides=(emphasized.strides[0] * hop, emphasized.strides[0]),
    )
    mag = np.abs(np.fft.rfft(frames * win, n=n_fft))
    pow_spec = (mag ** 2) / n_fft

    # Log-mel-like 32-band filterbank summary + DCT cepstral coefficients
    n_bands = 32
    band_edges = np.linspace(0, pow_spec.shape[1], n_bands + 1, dtype=int)
    energies = np.zeros((num_frames, n_bands), dtype=np.float32)
    for b in range(n_bands):
        lo, hi = band_edges[b], max(band_edges[b] + 1, band_edges[b + 1])
        energies[:, b] = np.mean(pow_spec[:, lo:hi], axis=1)

    log_e = np.log(energies + 1e-8)
    mfcc = dct(log_e, type=2, axis=1, norm="ortho")[:, 1:21]
    mean_vec = np.mean(mfcc, axis=0)
    std_vec = np.std(mfcc, axis=0)
    emb = _l2_normalize(np.concatenate([mean_vec, std_vec]).astype(np.float32))
    return [round(float(x), 6) for x in emb]


class FaceAnalyzer:
    """CPU-only face detector & lightweight crop descriptor (0 GB VRAM)."""

    def __init__(self) -> None:
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect_and_embed(self, frame_bgr: np.ndarray | None) -> tuple[bool, list[float]]:
        """Return (face_found, normalized_64x64_lbp_gradient_embedding)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return False, []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(60, 60),
        )
        if len(faces) == 0:
            return False, []

        # Pick largest face
        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        crop = cv2.resize(gray[y : y + h, x : x + w], (64, 64), interpolation=cv2.INTER_AREA)
        crop = cv2.equalizeHist(crop).astype(np.float32) / 255.0

        # 8x8 spatial block gradient + intensity descriptor (compact 256-d vector)
        gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)

        features: list[float] = []
        for r in range(0, 64, 8):
            for c in range(0, 64, 8):
                patch = crop[r : r + 8, c : c + 8]
                mpatch = mag[r : r + 8, c : c + 8]
                features.extend(
                    [
                        float(np.mean(patch)),
                        float(np.std(patch)),
                        float(np.mean(mpatch)),
                        float(np.std(mpatch)),
                    ]
                )

        emb = _l2_normalize(np.asarray(features, dtype=np.float32))
        return True, [round(float(v), 6) for v in emb]


def _normalize_passphrase(passphrase: str) -> str:
    """Strip punctuation & extra spaces so 'It's me, Aivera.' matches 'Its me AIVERA'."""
    cleaned = re.sub(r"[^a-z0-9\s]", "", passphrase.lower())
    return " ".join(cleaned.split())


def hash_passphrase(passphrase: str, salt: str | None = None) -> tuple[str, str]:
    """Create salted PBKDF2-HMAC-SHA256 hash of dark-room secret passphrase."""
    clean = _normalize_passphrase(passphrase)
    use_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", clean.encode("utf-8"), use_salt.encode("utf-8"), 120_000)
    return use_salt, digest.hex()


def verify_passphrase_hash(passphrase: str, salt: str, expected_hex: str) -> bool:
    """Constant-time verification of the dark-room secret passphrase."""
    if not passphrase.strip() or not salt or not expected_hex:
        return False
    _, actual_hex = hash_passphrase(passphrase, salt=salt)
    if hmac.compare_digest(actual_hex, expected_hex):
        return True
    # Also accept Whisper phonetic variants of 'aivera' and 'redowan' inside spoken passphrases
    norm = _normalize_passphrase(passphrase)
    for av in ("aivera", "avera", "avira", "ivera", "rivera", "a vera", "vera"):
        if av in norm:
            cand = norm.replace(av, "aivera")
            for rn in ("redowan", "redwan", "reduan", "ridwan", "redoan", "red one", "radwan"):
                if rn in cand:
                    _, alt_hex = hash_passphrase(cand.replace(rn, "redowan"), salt=salt)
                    if hmac.compare_digest(alt_hex, expected_hex):
                        return True
            _, alt_hex = hash_passphrase(cand, salt=salt)
            if hmac.compare_digest(alt_hex, expected_hex):
                return True
    return False


@dataclass
class BiometricProfile:
    """Stored owner identity profile inside Data_Center/models/biometric_profile.json."""

    owner_name: str = "Tanvir"
    wake_word: str = "hey_jarvis"
    sleep_phrases: list[str] = field(default_factory=lambda: list(DEFAULT_SLEEP_PHRASES))
    voice_embeddings: list[list[float]] = field(default_factory=list)
    face_embeddings: list[list[float]] = field(default_factory=list)
    passphrase_salt: str = ""
    passphrase_hash: str = ""

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "owner_name": self.owner_name,
                    "wake_word": self.wake_word,
                    "sleep_phrases": self.sleep_phrases,
                    "voice_embeddings": self.voice_embeddings,
                    "face_embeddings": self.face_embeddings,
                    "passphrase_salt": self.passphrase_salt,
                    "passphrase_hash": self.passphrase_hash,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "BiometricProfile | None":
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                owner_name=str(raw.get("owner_name", "Tanvir")),
                wake_word=str(raw.get("wake_word", "hey_jarvis")),
                sleep_phrases=list(raw.get("sleep_phrases") or DEFAULT_SLEEP_PHRASES),
                voice_embeddings=list(raw.get("voice_embeddings") or []),
                face_embeddings=list(raw.get("face_embeddings") or []),
                passphrase_salt=str(raw.get("passphrase_salt", "")),
                passphrase_hash=str(raw.get("passphrase_hash", "")),
            )
        except Exception:
            return None


@dataclass(frozen=True)
class AuthDecision:
    """Outcome of a dual-factor wake/security check."""

    authorized: bool
    mode: str  # 'voice+face', 'dark_room_passphrase', 'unenrolled', 'denied_unknown_face', etc.
    message: str
    voice_score: float = 0.0
    face_score: float = 0.0
    dark_room: bool = False


class SecurityGate:
    """Enforces Voice+Face, Dark-Room Passphrase, 15-min Lease, and Sleep Word checks."""

    VOICE_THRESHOLD = 0.68
    FACE_THRESHOLD = 0.72
    DARK_LUMA_THRESHOLD = 38.0
    LEASE_SECONDS = 15 * 60
    WALK_AWAY_LOCK_SECONDS = 120

    def __init__(
        self,
        profile_path: Path,
        face_analyzer: FaceAnalyzer | None = None,
    ) -> None:
        self.profile_path = profile_path
        self.face_analyzer = face_analyzer or FaceAnalyzer()
        self.profile = BiometricProfile.load(profile_path)
        self._lease_expires_at: float = 0.0
        self._last_presence_at: float = 0.0

    @property
    def is_enrolled(self) -> bool:
        return self.profile is not None and (
            bool(self.profile.voice_embeddings) or bool(self.profile.face_embeddings)
        )

    def has_active_lease(self) -> bool:
        """Return True if user is authenticated and has not walked away."""
        now = time.monotonic()
        if now > self._lease_expires_at:
            return False
        if self._last_presence_at and (now - self._last_presence_at) > self.WALK_AWAY_LOCK_SECONDS:
            self.revoke_lease()
            return False
        return True

    def refresh_presence(self) -> None:
        """Called by 20s presence tick while owner is at the desk."""
        if time.monotonic() <= self._lease_expires_at:
            self._last_presence_at = time.monotonic()

    def revoke_lease(self) -> None:
        """Immediately lock the session (on sleep word or 2-min walk-away)."""
        self._lease_expires_at = 0.0
        self._last_presence_at = 0.0

    def _grant_lease(self) -> None:
        now = time.monotonic()
        self._lease_expires_at = now + self.LEASE_SECONDS
        self._last_presence_at = now

    def is_sleep_command(self, text: str) -> bool:
        """Return True only when spoken text matches the full enrolled sleep phrase."""
        norm = _normalize_passphrase(text)
        if not norm:
            return False
        norm = re.sub(r"\bokay\b", "ok", norm)
        for variant in ("a vera", "avera", "avira", "ivera", "rivera", "viara", "vera"):
            norm = re.sub(rf"\b{re.escape(variant)}\b", "aivera", norm)

        phrases = self.profile.sleep_phrases if self.profile else list(DEFAULT_SLEEP_PHRASES)
        for phrase in phrases:
            p_norm = re.sub(r"\bokay\b", "ok", _normalize_passphrase(phrase))
            if not p_norm:
                continue
            if p_norm in norm or difflib.SequenceMatcher(None, norm, p_norm).ratio() >= 0.88:
                return True
        return False

    def verify_wake(
        self,
        pcm_int16: bytes,
        frame_bgr: np.ndarray | None,
        spoken_text: str = "",
    ) -> AuthDecision:
        """Verify owner identity using Voice+Face or Dark-Room Voice+Secret Passphrase."""
        if not self.is_enrolled or self.profile is None:
            self._grant_lease()
            return AuthDecision(
                authorized=True,
                mode="unenrolled",
                message="Welcome! Identity enrollment not set yet (run enroll_identity.py to lock).",
            )

        # 1. Score Voice
        voice_emb = extract_voice_embedding(pcm_int16) if pcm_int16 else []
        voice_score = max(
            (cosine_similarity(voice_emb, ref) for ref in self.profile.voice_embeddings),
            default=0.0,
        )

        # 2. Score Face & Room Brightness
        face_found, face_emb = self.face_analyzer.detect_and_embed(frame_bgr)
        face_score = (
            max(
                (cosine_similarity(face_emb, ref) for ref in self.profile.face_embeddings),
                default=0.0,
            )
            if face_found
            else 0.0
        )

        brightness = 255.0
        if frame_bgr is not None and frame_bgr.size > 0:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
        is_dark = (not face_found) and (brightness < self.DARK_LUMA_THRESHOLD)

        # 3. Decision Logic
        if face_found:
            if face_score < self.FACE_THRESHOLD:
                self.revoke_lease()
                return AuthDecision(
                    authorized=False,
                    mode="denied_unknown_face",
                    message="Access denied. Face does not match the authorized owner. Returning to sleep.",
                    voice_score=round(voice_score, 3),
                    face_score=round(face_score, 3),
                    dark_room=False,
                )
            if voice_score >= self.VOICE_THRESHOLD or not self.profile.voice_embeddings:
                self._grant_lease()
                return AuthDecision(
                    authorized=True,
                    mode="voice+face",
                    message=f"Welcome back, {self.profile.owner_name}. Identity verified.",
                    voice_score=round(voice_score, 3),
                    face_score=round(face_score, 3),
                    dark_room=False,
                )
            self.revoke_lease()
            return AuthDecision(
                authorized=False,
                mode="denied_voice_mismatch",
                message="Access denied. Voice did not match. Returning to sleep.",
                voice_score=round(voice_score, 3),
                face_score=round(face_score, 3),
                dark_room=False,
            )

        # 4. Dark-Room or Camera-Unavailable Fallback -> Voice/Typed Secret Passphrase
        if is_dark or frame_bgr is None or not self.profile.face_embeddings:
            pass_ok = verify_passphrase_hash(
                spoken_text,
                self.profile.passphrase_salt,
                self.profile.passphrase_hash,
            )
            voice_ok = (
                (not pcm_int16)
                or (not self.profile.voice_embeddings)
                or (voice_score >= self.VOICE_THRESHOLD)
            )
            if pass_ok and voice_ok:
                self._grant_lease()
                return AuthDecision(
                    authorized=True,
                    mode="dark_room_passphrase",
                    message=f"Passphrase verified. Welcome back, {self.profile.owner_name}.",
                    voice_score=round(voice_score, 3),
                    face_score=0.0,
                    dark_room=True,
                )
            return AuthDecision(
                authorized=False,
                mode="dark_room_need_passphrase",
                message="Camera unavailable or dark room. Please speak or type your secret passphrase.",
                voice_score=round(voice_score, 3),
                face_score=0.0,
                dark_room=True,
            )

        self.revoke_lease()
        return AuthDecision(
            authorized=False,
            mode="denied_no_face",
            message="Face not detected. Please look at the camera or speak your secret passphrase.",
            voice_score=round(voice_score, 3),
            face_score=0.0,
            dark_room=False,
        )


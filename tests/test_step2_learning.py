"""Step 2 verification & speed benchmark tests: Combined Banglish Learning Engine."""

import asyncio
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from aivera.brain.learning import (
    BanglishLearningEngine,
    banglish_phonetic_key,
)
from aivera.core.app import create_app
from aivera.core.config import Settings
from aivera.memory.database import EMBEDDING_DIM, LocalDatabase


class DeterministicEmbedder:
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * EMBEDDING_DIM
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % EMBEDDING_DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_passage(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_phonetic_sound_key_unifies_banglish_and_whisper_spellings() -> None:
    # 'ekhon' variants including Whisper's 'aikun'
    ekhon_keys = {banglish_phonetic_key(w) for w in ("ekhon", "akhon", "akhn", "ekhn", "aikun")}
    assert len(ekhon_keys) == 1

    # 'baje' vs Whisper's 'waje'
    assert banglish_phonetic_key("baje") == banglish_phonetic_key("waje")

    # 'koyta' vs 'koita' & 'raikho' vs 'rakho'
    assert banglish_phonetic_key("koyta") == banglish_phonetic_key("koita")
    assert banglish_phonetic_key("raikho") == banglish_phonetic_key("rakho")


def test_ultra_fast_preprocess_latency_and_glossary(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "learn.db")
    engine = BanglishLearningEngine(
        db=db,
        models_dir=tmp_path / "models",
        dataset_path=tmp_path / "datasets" / "banglish.jsonl",
    )

    # Warm run across messy Banglish + Whisper spelling
    res = engine.preprocess("Bhai akhn pera nai, kalke 5pm e dekho")
    assert res.preprocess_ms < 15.0  # Typically ~1-3 ms on laptop CPU
    decoded_canonicals = {canon for _, canon, _ in res.decoded_terms}
    assert "ekhon" in decoded_canonicals
    assert "pera nai" in decoded_canonicals
    assert "kalke" in decoded_canonicals
    assert "Personal Banglish Glossary" in res.cheat_sheet


def test_two_strike_candidate_promotion_and_correction_learning(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "promote.db")
    dataset_file = tmp_path / "datasets" / "banglish_training.jsonl"
    engine = BanglishLearningEngine(
        db=db,
        models_dir=tmp_path / "models",
        dataset_path=dataset_file,
    )

    # 1st auto-spotted slang occurrence -> stays 'candidate' (anti-junk protection)
    engine.learn_from_turn(
        user_text="Bhai ajke amar matha ghurteche, full jhamela",
        previous_user_text=None,
        assistant_reply="Ektu rest nen bhai.",
        language="banglish",
        intent="general_chat",
        new_banglish=[{"term": "jhamela", "canonical": "jhamela", "meaning": "trouble / hassle"}],
    )
    assert engine.stats()["candidate_terms"] == 1
    assert "jhamela" not in {c for _, c, _ in engine.preprocess("full jhamela").decoded_terms}

    # 2nd occurrence -> automatically promoted to 'verified' & active in RAM cache!
    engine.learn_from_turn(
        user_text="Office e abar jhamela lagse",
        previous_user_text=None,
        assistant_reply="Ki jhamela hoise?",
        language="banglish",
        intent="general_chat",
        new_banglish=[{"term": "jhamela", "canonical": "jhamela", "meaning": "trouble / hassle"}],
    )
    assert engine.stats()["candidate_terms"] == 0
    assert "jhamela" in {c for _, c, _ in engine.preprocess("full jhamela").decoded_terms}

    # Mistake correction learning: user corrects previous misunderstood Whisper phrase
    engine.learn_from_turn(
        user_text="Na, ami bolsi ekhon koyta baje",
        previous_user_text="Kata bende?",
        assistant_reply="Got it! Ekhon 8:30 PM baje.",
        language="banglish",
        intent="time_query",
    )
    corr_prep = engine.preprocess("Kata bende?")
    assert corr_prep.matched_correction is not None
    assert "ekhon koyta baje" in corr_prep.matched_correction[0]
    assert corr_prep.predicted_intent == "time_query"
    assert corr_prep.intent_confidence >= 0.95

    # Clean Banglish turns were logged to JSONL dataset; secret-redacted turns are skipped
    engine.learn_from_turn(
        user_text="Amar OTP [REDACTED_OTP_1] pathaisi",
        previous_user_text=None,
        assistant_reply="Received safely.",
        language="banglish",
        intent="general_chat",
        redacted_count=1,
    )
    lines = [json.loads(line) for line in dataset_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert all("REDACTED" not in json.dumps(row) for row in lines)


def test_predictive_prefetch_cuts_time_query_to_single_llm_call(tmp_path: Path) -> None:
    cfg = Settings(aivera_data_dir=tmp_path, gemini_api_key="test-key", groq_api_key="")
    app = create_app(cfg, embedder=DeterministicEmbedder())

    llm_calls = 0
    injected_messages: list[dict] = []

    async def fake_acompletion(**kwargs):
        nonlocal llm_calls
        llm_calls += 1
        injected_messages.extend(kwargs["messages"])
        # Because get_current_time was predictively pre-fetched, tools are omitted (1-trip fast path!)
        assert "tools" not in kwargs
        return SimpleNamespace(
            model="qwen/qwen3.8-27b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"reply": "Akhon 8:35 PM (Asia/Dhaka).", "language": "banglish", "intent": "time_query"}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=110, completion_tokens=18),
        )

    with patch("aivera.brain.orchestrator.litellm.acompletion", side_effect=fake_acompletion):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/console") as ws:
                ws.receive_json()
                ws.send_json({"text": "Aikun ko ita waje?"})
                reply = ws.receive_json()
                assert reply["type"] == "reply"
                assert "get_current_time" in reply["tools_used"]
                assert reply["preprocess_ms"] >= 0.0

            # Test /learning/teach and /learning/stats endpoints
            teach_res = client.post(
                "/learning/teach",
                json={"phrase": "poysha nai", "meaning": "budget is tight", "intent_hint": "expense_log"},
            )
            assert teach_res.status_code == 200
            stats = client.get("/learning/stats").json()
            assert stats["verified_banglish_terms"] > 50

    assert llm_calls == 1
    assert any("Pre-fetched Live Tool Result [get_current_time]" in m["content"] for m in injected_messages)


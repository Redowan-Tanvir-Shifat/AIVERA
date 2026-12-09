"""Ultra-Fast Combined Banglish Learning Engine (Step 2).

Combines 4 local buckets with <3 ms pre-processing overhead and 0 ms async post-reply learning:
1. RAM-cached Banglish Word & Phonetic Sound-Key Map (`banglish_lexicon`)
2. Mistake & Correction Memory (`learning_corrections`)
3. Golden Banglish Few-Shot Examples via SQLite FTS5 + JSONL fine-tune dataset
4. Online CPU Character-Ngram Habit Classifier (`HashingVectorizer` + `SGDClassifier`)
"""

import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from aivera.memory.database import LocalDatabase

ALL_INTENTS: tuple[str, ...] = (
    "time_query",
    "memory_save",
    "memory_recall",
    "memory_forget",
    "urgent_alert",
    "casual_low",
    "expense_log",
    "general_chat",
)

# Common English words excluded from fuzzy phonetic skeleton matching to avoid false collisions
_ENGLISH_PHONETIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "what", "when", "where", "which", "while", "with", "will", "would", "work",
        "wife", "want", "well", "week", "word", "make", "made", "more", "most", "much",
        "must", "name", "need", "next", "nice", "none", "note", "time", "take", "talk",
        "tell", "test", "than", "that", "them", "then", "they", "this", "todo", "tool",
        "like", "list", "live", "load", "lock", "long", "look", "love", "save", "said",
        "same", "send", "show", "some", "stop", "sure", "call", "code", "come", "copy",
        "cost", "data", "date", "done", "down", "edit", "exit", "fact", "fast", "file",
        "find", "free", "from", "full", "give", "good", "have", "help", "here", "high",
        "home", "hour", "info", "into", "item", "just", "keep", "kind", "know", "last",
        "late", "mode", "mute", "only", "open", "over", "pass", "path", "pick", "plan",
        "play", "plus", "port", "post", "quit", "read", "real", "rest", "role", "room",
        "rule", "safe", "stat", "task", "team", "text", "turn", "type", "user", "very",
        "view", "wait", "wake", "walk", "warn", "year", "your", "zero", "please", "remember",
        "forget", "delete", "status", "check", "today", "hello", "jarvis", "aivera", "dhaka",
    }
)

# Pre-seeded Bangladeshi Banglish vocabulary (variant, canonical, meaning, intent_hint)
SEED_BANGLISH_LEXICON: tuple[tuple[str, str, str, str], ...] = (
    ("ekhon", "ekhon", "right now", "time_query"),
    ("akhon", "ekhon", "right now", "time_query"),
    ("akhn", "ekhon", "right now", "time_query"),
    ("ekhn", "ekhon", "right now", "time_query"),
    ("aikun", "ekhon", "right now", "time_query"),
    ("koyta", "koyta", "what time / how many", "time_query"),
    ("koita", "koyta", "what time / how many", "time_query"),
    ("baje", "baje", "o'clock / time", "time_query"),
    ("waje", "baje", "o'clock / time", "time_query"),
    ("koyta baje", "koyta baje", "what time is it", "time_query"),
    ("koita baje", "koyta baje", "what time is it", "time_query"),
    ("ajke", "ajke", "today", ""),
    ("ajk", "ajke", "today", ""),
    ("kal", "kal", "tomorrow or yesterday (by tense)", ""),
    ("kalke", "kalke", "tomorrow", ""),
    ("parshu", "parshu", "day after tomorrow", ""),
    ("porshu", "parshu", "day after tomorrow", ""),
    ("mone rakho", "mone rakho", "remember / save to memory", "memory_save"),
    ("mone raikho", "mone rakho", "remember / save to memory", "memory_save"),
    ("mone rekho", "mone rakho", "remember / save to memory", "memory_save"),
    ("raikho", "rakho", "keep / save", "memory_save"),
    ("rakho", "rakho", "keep / save", "memory_save"),
    ("bhule jao", "bhule jao", "forget / delete from memory", "memory_forget"),
    ("muche felo", "muche felo", "delete / erase", "memory_forget"),
    ("muccho", "muche felo", "delete / erase", "memory_forget"),
    ("arjent", "urgent", "urgent / high priority", "urgent_alert"),
    ("arznt", "urgent", "urgent / high priority", "urgent_alert"),
    ("taratari", "taratari", "quickly / urgent", "urgent_alert"),
    ("ekhoni", "ekhoni", "immediately / right this moment", "urgent_alert"),
    ("bipod", "bipod", "danger / emergency", "urgent_alert"),
    ("pera nai", "pera nai", "no problem / low urgency / no rush", "casual_low"),
    ("somossa nai", "somossa nai", "no problem / low priority", "casual_low"),
    ("pore dekhbo", "pore dekhbo", "will check later / low urgency", "casual_low"),
    ("ki obostha", "ki obostha", "how are things / status update", "general_chat"),
    ("ki khobor", "ki khobor", "what's the news / how are you", "general_chat"),
    ("scene ki", "scene ki", "what's the current status", "general_chat"),
    ("bhai", "bhai", "brother (polite/friendly address)", ""),
    ("apu", "apu", "sister (polite/friendly address)", ""),
    ("pathay diyen", "pathay diyen", "please send", ""),
    ("pathai dio", "pathai dio", "please send", ""),
    ("janaiyo", "janaiyo", "please let me know", ""),
    ("ektu dekhen", "ektu dekhen", "please review / handle this", ""),
    ("taka", "taka", "BDT currency", "expense_log"),
    ("tk", "taka", "BDT currency", "expense_log"),
    ("khoroch", "khoroch", "expense / spent", "expense_log"),
    ("khoroch hoise", "khoroch hoise", "money was spent", "expense_log"),
    ("hisab", "hisab", "account / expense calculation", "expense_log"),
    ("bazar", "bazar", "grocery shopping", "expense_log"),
    ("bkash", "bKash", "bKash mobile payment (BDT)", "expense_log"),
    ("nagad", "Nagad", "Nagad mobile payment (BDT)", "expense_log"),
    ("amar", "amar", "my / mine", ""),
    ("apnar", "apnar", "your (polite)", ""),
    ("nam", "nam", "name", "memory_recall"),
    ("naam", "nam", "name", "memory_recall"),
    ("kothay", "kothay", "where", "memory_recall"),
    ("koto", "koto", "how much", ""),
    ("lagbe", "lagbe", "needed / required", ""),
    ("dorkar", "dorkar", "necessary / needed", ""),
    ("thik ache", "thik ache", "okay / understood", "casual_low"),
    ("accha", "accha", "okay / got it", "casual_low"),
)

# Balanced seed training pairs for fast <15 ms cold-start initialization of SGDClassifier
SEED_TRAINING_SAMPLES: tuple[tuple[str, str], ...] = (
    ("ekhon koyta baje", "time_query"),
    ("akhn koita baje", "time_query"),
    ("aikun ko ita waje", "time_query"),
    ("what time is it right now", "time_query"),
    ("ajke date ar time koto", "time_query"),
    ("tell me the current dhaka time", "time_query"),
    ("eta mone rakho please", "memory_save"),
    ("amar wife er nam fariha mone raikho", "memory_save"),
    ("remember that my favorite stack is fastapi", "memory_save"),
    ("save this note to memory", "memory_save"),
    ("amar tech stack ki mone ache", "memory_recall"),
    ("amar wife er nam ki", "memory_recall"),
    ("what do you remember about my preferences", "memory_recall"),
    ("do you know my wife's name", "memory_recall"),
    ("forget what i just said", "memory_forget"),
    ("ei memory ta bhule jao muche felo", "memory_forget"),
    ("delete that note from memory", "memory_forget"),
    ("bhai arjent call dite bolse client ekhoni", "urgent_alert"),
    ("emergency hospital jete hobe urgent", "urgent_alert"),
    ("deadline ajke 5pm taratari dekhen", "urgent_alert"),
    ("pera nai bhai pore dekhbo somossa nai", "casual_low"),
    ("haha ok thik ache accha", "casual_low"),
    ("good morning ki obostha bhai", "general_chat"),
    ("explain how async python works", "general_chat"),
    ("lunch e 450 taka khoroch hoise", "expense_log"),
    ("spent 1200 tk on bazar via bkash", "expense_log"),
    ("ajke amar koto taka khoroch holo hisab dao", "expense_log"),
)


def banglish_phonetic_key(text: str) -> str:
    """Compute phonetic sound-skeleton so ekhon/akhn/aikun & baje/waje share one key."""
    w = re.sub(r"[^a-z0-9]", "", text.lower())
    if len(w) <= 2:
        return w

    # Normalize common Romanized Bangla consonant variations & Whisper substitutions
    for src, dst in (
        ("chh", "c"),
        ("ch", "c"),
        ("kh", "k"),
        ("gh", "g"),
        ("jh", "j"),
        ("th", "t"),
        ("dh", "d"),
        ("ph", "f"),
        ("bh", "b"),
        ("sh", "s"),
        ("ng", "n"),
        ("w", "b"),
        ("v", "b"),
        ("z", "j"),
        ("q", "k"),
        ("y", "i"),
    ):
        w = w.replace(src, dst)

    # Collapse repeated adjacent characters ('rakkho' -> 'rako')
    w = re.sub(r"(.)\1+", r"\1", w)

    starts_with_vowel = w[0] in "aeiou"
    consonants = re.sub(r"[aeiou]", "", w)
    if len(consonants) >= 2:
        return ("e" if starts_with_vowel else "") + consonants
    return w


def phrase_phonetic_signature(phrase: str) -> str:
    """Compute space-joined phonetic signature across an entire short utterance."""
    tokens = re.findall(r"[a-zA-Z0-9]+", phrase.lower())
    return " ".join(banglish_phonetic_key(t) for t in tokens if t)


@dataclass(frozen=True)
class LexiconEntry:
    """In-memory cached Banglish lexicon record."""

    variant: str
    phonetic_key: str
    canonical: str
    meaning: str
    intent_hint: str = ""


@dataclass(frozen=True)
class PreprocessResult:
    """Ultra-fast (<3 ms) local pre-analysis and cheat-sheet for Gemma/Qwen."""

    decoded_terms: list[tuple[str, str, str]] = field(default_factory=list)
    matched_correction: tuple[str, str] | None = None  # (true_meaning, correct_intent)
    predicted_intent: str = "general_chat"
    intent_confidence: float = 0.0
    few_shot_examples: list[tuple[str, str]] = field(default_factory=list)
    cheat_sheet: str = ""
    preprocess_ms: float = 0.0


class LocalHabitClassifier:
    """Incremental CPU char-ngram SGDClassifier (<1.5 ms predict & partial_fit)."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            n_features=2**14,
            alternate_sign=False,
            norm="l2",
        )
        self._clf: SGDClassifier
        self.update_count: int = 0
        self._load_or_bootstrap()

    def _load_or_bootstrap(self) -> None:
        if self.model_path.exists():
            try:
                saved = joblib.load(self.model_path)
                self._clf = saved["clf"]
                self.update_count = int(saved.get("update_count", 0))
                return
            except Exception:
                pass

        clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, random_state=42)
        texts = [t for t, _ in SEED_TRAINING_SAMPLES]
        labels = [lbl for _, lbl in SEED_TRAINING_SAMPLES]
        X = self._vectorizer.transform(texts)
        # Run 3 quick passes on tiny seed set so initial probabilities are well-separated
        for _ in range(3):
            clf.partial_fit(X, labels, classes=np.array(ALL_INTENTS))
        self._clf = clf
        self._persist()

    def _persist(self) -> None:
        tmp = self.model_path.with_suffix(".joblib.tmp")
        joblib.dump({"clf": self._clf, "update_count": self.update_count}, tmp)
        tmp.replace(self.model_path)

    def predict(self, text: str) -> tuple[str, float]:
        """Predict (intent, probability) in ~1 ms on CPU."""
        if not text.strip():
            return "general_chat", 0.0
        X = self._vectorizer.transform([text.lower()])
        with self._lock:
            probs = self._clf.predict_proba(X)[0]
            best_idx = int(np.argmax(probs))
            return str(self._clf.classes_[best_idx]), round(float(probs[best_idx]), 4)

    def learn(self, text: str, intent: str) -> None:
        """Incrementally update weights online in <2 ms and persist atomically."""
        if intent not in ALL_INTENTS or not text.strip():
            return
        X = self._vectorizer.transform([text.lower()])
        with self._lock:
            self._clf.partial_fit(X, [intent], classes=np.array(ALL_INTENTS))
            self.update_count += 1
            self._persist()


class BanglishLearningEngine:
    """Unites RAM phonetic lexicon, mistake memory, FTS5 examples, and CPU classifier."""

    PROMOTION_THRESHOLD = 2  # Auto-spotted candidate words unlock after 2+ uses

    def __init__(
        self,
        db: LocalDatabase,
        models_dir: Path,
        dataset_path: Path,
    ) -> None:
        self.db = db
        self.dataset_path = dataset_path
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.classifier = LocalHabitClassifier(models_dir / "banglish_classifier.joblib")

        self._cache_lock = threading.Lock()
        self._exact_lexicon: dict[str, LexiconEntry] = {}
        self._multiword_phrases: list[LexiconEntry] = []
        self._phonetic_lexicon: dict[str, LexiconEntry] = {}
        self._corrections_exact: dict[str, tuple[str, str]] = {}
        self._corrections_phonetic: dict[str, tuple[str, str]] = {}
        self._example_count = 0
        self._total_preprocess_calls = 0
        self._total_preprocess_ms = 0.0

        self._seed_if_empty()
        self.reload_ram_cache()

    def _seed_if_empty(self) -> None:
        """Populate initial 60+ Banglish lexicon entries on first startup."""
        with self.db.connect() as conn:
            count = int(conn.execute("SELECT COUNT(*) FROM banglish_lexicon").fetchone()[0])
            if count > 0:
                return
            conn.executemany(
                """
                INSERT OR IGNORE INTO banglish_lexicon
                    (variant, phonetic_key, canonical, meaning, intent_hint, status, occurrences)
                VALUES (?, ?, ?, ?, ?, 'verified', 2)
                """,
                [
                    (v.lower(), banglish_phonetic_key(v), c, m, hint)
                    for v, c, m, hint in SEED_BANGLISH_LEXICON
                ],
            )

    def reload_ram_cache(self) -> None:
        """Load verified lexicon & corrections into O(1) RAM hash tables."""
        with self.db.connect() as conn:
            lex_rows = conn.execute(
                """
                SELECT variant, phonetic_key, canonical, meaning, intent_hint
                FROM banglish_lexicon
                WHERE status = 'verified'
                """
            ).fetchall()
            corr_rows = conn.execute(
                """
                SELECT raw_phrase, phonetic_phrase, true_meaning, correct_intent
                FROM learning_corrections
                """
            ).fetchall()
            ex_count = int(conn.execute("SELECT COUNT(*) FROM banglish_examples").fetchone()[0])

        exact: dict[str, LexiconEntry] = {}
        multi: list[LexiconEntry] = []
        phonetic: dict[str, LexiconEntry] = {}

        for r in lex_rows:
            entry = LexiconEntry(
                variant=str(r["variant"]).lower(),
                phonetic_key=str(r["phonetic_key"]),
                canonical=str(r["canonical"]),
                meaning=str(r["meaning"]),
                intent_hint=str(r["intent_hint"] or ""),
            )
            exact[entry.variant] = entry
            if " " in entry.variant:
                multi.append(entry)
            elif len(entry.phonetic_key) >= 2 and entry.phonetic_key not in phonetic:
                phonetic[entry.phonetic_key] = entry

        corr_exact: dict[str, tuple[str, str]] = {}
        corr_phon: dict[str, tuple[str, str]] = {}
        for r in corr_rows:
            raw_p = " ".join(str(r["raw_phrase"]).lower().split())
            phon_p = str(r["phonetic_phrase"])
            val = (str(r["true_meaning"]), str(r["correct_intent"]))
            corr_exact[raw_p] = val
            if phon_p:
                corr_phon[phon_p] = val

        with self._cache_lock:
            self._exact_lexicon = exact
            self._multiword_phrases = multi
            self._phonetic_lexicon = phonetic
            self._corrections_exact = corr_exact
            self._corrections_phonetic = corr_phon
            self._example_count = ex_count

    def preprocess(self, user_text: str) -> PreprocessResult:
        """Run <3 ms local Banglish decoding, classifier prediction & cheat-sheet build."""
        t0 = time.perf_counter()
        clean = " ".join(user_text.strip().split())
        if not clean:
            return PreprocessResult()

        lower_text = clean.lower()
        phon_sig = phrase_phonetic_signature(lower_text)

        decoded: list[tuple[str, str, str]] = []
        seen_canonicals: set[str] = set()
        hinted_intents: list[str] = []

        with self._cache_lock:
            # 1. Check past mistake/correction memory first (exact or phonetic signature)
            matched_corr = self._corrections_exact.get(lower_text) or self._corrections_phonetic.get(
                phon_sig
            )

            # 2. Match multi-word Banglish idioms ('pera nai', 'mone rakho', 'koyta baje')
            for entry in self._multiword_phrases:
                if entry.variant in lower_text and entry.canonical not in seen_canonicals:
                    seen_canonicals.add(entry.canonical)
                    decoded.append((entry.variant, entry.canonical, entry.meaning))
                    if entry.intent_hint:
                        hinted_intents.append(entry.intent_hint)

            # 3. Token-level exact + phonetic sound-key lookup
            tokens = re.findall(r"[a-zA-Z0-9]+", lower_text)
            for tok in tokens:
                entry = self._exact_lexicon.get(tok)
                if entry is None and len(tok) >= 4 and tok not in _ENGLISH_PHONETIC_STOPWORDS:
                    entry = self._phonetic_lexicon.get(banglish_phonetic_key(tok))
                if entry is not None and entry.canonical not in seen_canonicals:
                    seen_canonicals.add(entry.canonical)
                    decoded.append((tok, entry.canonical, entry.meaning))
                    if entry.intent_hint:
                        hinted_intents.append(entry.intent_hint)

        # 4. Fast CPU intent & urgency prediction (~1 ms)
        pred_intent, confidence = self.classifier.predict(lower_text)
        if matched_corr is not None and matched_corr[1] in ALL_INTENTS:
            pred_intent = matched_corr[1]
            confidence = 0.99
        elif hinted_intents:
            # Boost classifier confidence when strong lexicon intent cues agree
            top_hint = hinted_intents[0]
            if top_hint == pred_intent:
                confidence = min(0.98, round(confidence + 0.25, 4))
            elif confidence < 0.55 and top_hint in ALL_INTENTS:
                pred_intent = top_hint
                confidence = 0.78

        # 5. Fast FTS5 BM25 retrieval of top 2 verified Banglish examples (<1 ms)
        examples = self._recall_fts_examples(tokens, top_k=2)

        # 6. Assemble compact Cheat Sheet (only non-empty sections -> minimal prompt tokens)
        sections: list[str] = []
        if matched_corr is not None:
            sections.append(
                f"- Learned User Correction: '{clean}' means '{matched_corr[0]}' (intent={matched_corr[1]})."
            )
        if decoded:
            gloss = "; ".join(f"'{tok}' -> {canon} ({mean})" for tok, canon, mean in decoded[:6])
            sections.append(f"- Personal Banglish Glossary: {gloss}")
        if confidence >= 0.65 and pred_intent != "general_chat":
            sections.append(
                f"- Local Habit Brain Hint: likely intent='{pred_intent}' (confidence={confidence:.2f})"
            )
        if examples:
            ex_lines = " | ".join(f"User: '{u}' => AIVERA: '{a}'" for u, a in examples)
            sections.append(f"- Similar Verified Banglish Style: {ex_lines}")

        cheat_sheet = (
            "Internal Banglish Learning Cheat-Sheet:\n" + "\n".join(sections) if sections else ""
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        with self._cache_lock:
            self._total_preprocess_calls += 1
            self._total_preprocess_ms += elapsed_ms

        return PreprocessResult(
            decoded_terms=decoded,
            matched_correction=matched_corr,
            predicted_intent=pred_intent,
            intent_confidence=confidence,
            few_shot_examples=examples,
            cheat_sheet=cheat_sheet,
            preprocess_ms=elapsed_ms,
        )

    def _recall_fts_examples(self, tokens: list[str], top_k: int = 2) -> list[tuple[str, str]]:
        with self._cache_lock:
            if self._example_count == 0:
                return []
        valid = [t for t in tokens if len(t) >= 3][:8]
        if not valid:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in valid)
        try:
            with self.db.connect_fast() as conn:
                rows = conn.execute(
                    """
                    SELECT e.user_text, e.assistant_reply
                    FROM banglish_examples_fts f
                    JOIN banglish_examples e ON e.id = f.rowid
                    WHERE banglish_examples_fts MATCH ?
                    ORDER BY bm25(banglish_examples_fts)
                    LIMIT ?
                    """,
                    (fts_query, top_k),
                ).fetchall()
            return [(str(r["user_text"]), str(r["assistant_reply"])) for r in rows]
        except Exception:
            return []

    def teach_term(
        self,
        variant: str,
        meaning: str,
        canonical: str = "",
        intent_hint: str = "",
        verified: bool = True,
    ) -> str:
        """Explicitly or incrementally teach a Banglish word/phrase."""
        v_clean = " ".join(variant.strip().lower().split())
        m_clean = meaning.strip()
        if not v_clean or not m_clean:
            return "ignored"

        c_clean = (canonical.strip().lower() or v_clean)
        pkey = banglish_phonetic_key(v_clean)

        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT occurrences, status FROM banglish_lexicon WHERE variant = ?",
                (v_clean,),
            ).fetchone()

            if existing is None:
                status = "verified" if verified else "candidate"
                conn.execute(
                    """
                    INSERT INTO banglish_lexicon
                        (variant, phonetic_key, canonical, meaning, intent_hint, status, occurrences)
                    VALUES (?, ?, ?, ?, ?, ?, 1)
                    """,
                    (v_clean, pkey, c_clean, m_clean, intent_hint, status),
                )
                final_status = status
            else:
                new_occ = int(existing["occurrences"]) + 1
                was_verified = str(existing["status"]) == "verified"
                now_verified = verified or was_verified or (new_occ >= self.PROMOTION_THRESHOLD)
                final_status = "verified" if now_verified else "candidate"
                conn.execute(
                    """
                    UPDATE banglish_lexicon
                    SET meaning = ?, canonical = ?, intent_hint = COALESCE(NULLIF(?, ''), intent_hint),
                        occurrences = ?, status = ?, updated_at = datetime('now')
                    WHERE variant = ?
                    """,
                    (m_clean, c_clean, intent_hint, new_occ, final_status, v_clean),
                )

        if final_status == "verified":
            self.reload_ram_cache()
            if intent_hint in ALL_INTENTS:
                self.classifier.learn(v_clean, intent_hint)
        return final_status

    def record_correction(
        self,
        misunderstood_phrase: str,
        true_meaning: str,
        correct_intent: str = "general_chat",
    ) -> None:
        """Save a user correction so A.I.V.E.R.A. never repeats the same mistake."""
        raw_clean = " ".join(misunderstood_phrase.strip().lower().split())
        meaning_clean = true_meaning.strip()
        if not raw_clean or not meaning_clean:
            return

        phon_sig = phrase_phonetic_signature(raw_clean)
        intent_val = correct_intent if correct_intent in ALL_INTENTS else "general_chat"

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO learning_corrections
                    (raw_phrase, phonetic_phrase, true_meaning, correct_intent, hit_count)
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(raw_phrase) DO UPDATE SET
                    true_meaning = excluded.true_meaning,
                    correct_intent = excluded.correct_intent,
                    hit_count = learning_corrections.hit_count + 1,
                    updated_at = datetime('now')
                """,
                (raw_clean, phon_sig, meaning_clean, intent_val),
            )

        self.classifier.learn(raw_clean, intent_val)
        self.reload_ram_cache()

    def learn_from_turn(
        self,
        user_text: str,
        previous_user_text: str | None,
        assistant_reply: str,
        language: str,
        intent: str,
        correction_meaning: str = "",
        new_banglish: list[dict[str, str]] | None = None,
        redacted_count: int = 0,
    ) -> None:
        """Background learning task executed AFTER reply is sent (0 ms user wait)."""
        clean_user = " ".join(user_text.strip().split())
        if not clean_user:
            return

        # 1. Explicit inline pattern e.g. "'poysha nai' mane 'budget tight'"
        inline_match = re.search(
            r"['\"]([^'\"]{2,40})['\"]\s+(?:mane|means)\s+['\"]?([^'\".!?]{2,80})['\"]?",
            clean_user,
            flags=re.IGNORECASE,
        )
        if inline_match:
            self.teach_term(
                variant=inline_match.group(1),
                meaning=inline_match.group(2),
                verified=True,
            )

        # 2. Mistake correction learning (either LLM-detected or explicit Banglish cue)
        resolved_correction = correction_meaning.strip()
        if not resolved_correction and previous_user_text:
            corr_cue = re.match(
                r"(?i)^(?:na[,\s]+|no[,\s]+)(?:ami\s+bolsi|ami\s+bujhaisi|i\s+meant|eta\s+mane)\s+(.+)$",
                clean_user,
            )
            if corr_cue:
                resolved_correction = corr_cue.group(1).strip()

        if resolved_correction and previous_user_text:
            self.record_correction(
                misunderstood_phrase=previous_user_text,
                true_meaning=resolved_correction,
                correct_intent=intent if intent in ALL_INTENTS else "general_chat",
            )

        # 3. Candidate Banglish terms piggybacked from the single LLM JSON output
        for item in new_banglish or []:
            term = str(item.get("term", "")).strip()
            meaning = str(item.get("meaning", "")).strip()
            canonical = str(item.get("canonical", "")).strip()
            if term and meaning and len(term) >= 2:
                self.teach_term(
                    variant=term,
                    meaning=meaning,
                    canonical=canonical,
                    verified=False,  # 2-strike anti-junk candidate rule
                )

        # 4. Log clean, secret-free Banglish turns to FTS5 examples & Golden JSONL dataset
        if (
            language in ("banglish", "bn")
            and redacted_count == 0
            and len(clean_user) >= 6
            and assistant_reply.strip()
            and intent not in ("provider_unavailable", "config_missing")
        ):
            self._save_golden_example(clean_user, assistant_reply.strip(), intent)
            if intent in ALL_INTENTS and intent != "general_chat":
                self.classifier.learn(clean_user, intent)

    def _save_golden_example(self, user_text: str, assistant_reply: str, intent: str) -> None:
        with self.db.connect() as conn:
            dup = conn.execute(
                "SELECT id FROM banglish_examples WHERE lower(user_text) = lower(?) LIMIT 1",
                (user_text,),
            ).fetchone()
            if dup is not None:
                return
            conn.execute(
                """
                INSERT INTO banglish_examples (user_text, assistant_reply, intent)
                VALUES (?, ?, ?)
                """,
                (user_text, assistant_reply, intent),
            )
        with self._cache_lock:
            self._example_count += 1

        record = {
            "messages": [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_reply},
            ],
            "intent": intent,
        }
        with self.dataset_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def stats(self) -> dict[str, Any]:
        """Return live telemetry on the 4 Banglish learning buckets & speed."""
        with self.db.connect() as conn:
            verified_words = int(
                conn.execute(
                    "SELECT COUNT(*) FROM banglish_lexicon WHERE status = 'verified'"
                ).fetchone()[0]
            )
            candidate_words = int(
                conn.execute(
                    "SELECT COUNT(*) FROM banglish_lexicon WHERE status = 'candidate'"
                ).fetchone()[0]
            )
            corrections = int(
                conn.execute("SELECT COUNT(*) FROM learning_corrections").fetchone()[0]
            )
            examples = int(conn.execute("SELECT COUNT(*) FROM banglish_examples").fetchone()[0])

        dataset_lines = 0
        if self.dataset_path.exists():
            with self.dataset_path.open("r", encoding="utf-8") as f:
                dataset_lines = sum(1 for _ in f)

        with self._cache_lock:
            calls = self._total_preprocess_calls
            avg_ms = round(self._total_preprocess_ms / calls, 3) if calls else 0.0

        return {
            "verified_banglish_terms": verified_words,
            "candidate_terms": candidate_words,
            "learned_corrections": corrections,
            "golden_fts_examples": examples,
            "jsonl_dataset_rows": dataset_lines,
            "classifier_online_updates": self.classifier.update_count,
            "avg_preprocess_ms": avg_ms,
        }

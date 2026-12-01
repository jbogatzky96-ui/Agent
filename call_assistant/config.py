from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Conversation language: what speech recognition expects and what the answers are written in.
LANGUAGES: dict[str, dict[str, str]] = {
    "de": {"label": "Deutsch", "stt": "de", "answer": "German", "uncertain": '"(unsicher)"'},
    "en": {"label": "English", "stt": "en", "answer": "English", "uncertain": '"(uncertain)"'},
    "auto": {
        "label": "Auto (DE+EN)",
        "stt": "multi",  # Deepgram Nova-3 multilingual: recognizes both, also within one sentence
        "answer": "German or English, matching the language the question or topic was spoken in",
        "uncertain": '"(unsicher)" in German or "(uncertain)" in English answers',
    },
}


@dataclass
class AudioConfig:
    capture_mic: bool = True
    # Substring of the device name; empty means the Windows default device.
    loopback_device: str = ""
    mic_device: str = ""
    chunk_ms: int = 50


@dataclass
class DeepgramConfig:
    model: str = "nova-3"
    language: str = "de"
    endpointing_ms: int = 300
    utterance_end_ms: int = 1000
    # Domain terms (names, products, abbreviations) that the recognizer should prefer.
    keyterms: list[str] = field(default_factory=list)


@dataclass
class LLMConfig:
    # Continuous feed: after each new segment of the conversation, one short card (or nothing).
    feed_enabled: bool = True
    feed_model: str = "claude-haiku-5-5"
    feed_effort: str = "low"
    feed_max_tokens: int = 1500
    feed_min_words: int = 6  # shorter segments are collected until enough was said (or a "?" appears)
    feed_on_my_speech: bool = False  # also create cards after you speak
    feed_transcript_chars: int = 20000
    feed_max_words: int = 150
    # Second stage: for FRAGE cards the stronger model appends a thorough answer to the same card.
    deepen_questions: bool = True
    deepen_effort: str = "medium"
    # Stronger model, used for the second stage and for the hotkey.
    answer_model: str = "claude-opus-5-5"
    answer_effort: str = "low"
    answer_max_tokens: int = 4000
    answer_max_words: int = 220
    # Interview practice: one thorough card per question, no second stage, latency matters less.
    practice_model: str = "claude-opus-5-5"
    practice_effort: str = "medium"
    practice_max_words: int = 280
    answer_transcript_chars: int = 60000
    use_refusal_fallback: bool = True


@dataclass
class UIConfig:
    opacity: float = 0.93
    font_size: int = 11
    width: int = 480
    height: int = 600
    hotkey_answer: str = "ctrl+alt+a"
    hotkey_toggle: str = "ctrl+alt+h"
    hotkey_start_stop: str = "ctrl+alt+s"
    hotkey_pause: str = "ctrl+alt+p"


@dataclass
class AppConfig:
    mode: str = "meeting"  # "meeting" (live help in calls) or "practice" (interview practice with model answers)
    language: str = "de"  # "de", "en" or "auto" (German and English mixed); also selectable in the window
    protocol_language: str = "Deutsch"  # language of the summary in the protocol
    my_name: str = ""
    me_label: str = "Ich"
    them_label: str = "Gegenüber"
    context_dir: str = "context"
    save_transcript: bool = False
    transcript_dir: str = "transcripts"
    protocol_dir: str = "protokolle"  # minutes are written here after every session
    protocol_summary: bool = True
    protocol_docx: bool = True
    audio: AudioConfig = field(default_factory=AudioConfig)
    deepgram: DeepgramConfig = field(default_factory=DeepgramConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ui: UIConfig = field(default_factory=UIConfig)


# Keys from earlier versions; ignored so an old config.toml keeps working.
REMOVED_KEYS = {
    "llm.detection_enabled", "llm.detector_model", "llm.detector_effort",
    "llm.detector_window_turns", "llm.min_question_words",
    "answer_language", "deepgram.language",  # replaced by the top-level "language"
}


def _apply(target: Any, data: dict[str, Any], path: str = "") -> None:
    known = {f.name: f for f in fields(target)}
    for key, value in data.items():
        if f"{path}{key}" in REMOVED_KEYS:
            log.warning("Config key %s%s is no longer used and ignored", path, key)
            continue
        if key not in known:
            raise ValueError(f"Unknown config key: {path}{key}")
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"Config section [{path}{key}] must be a table")
            _apply(current, value, f"{path}{key}.")
        else:
            setattr(target, key, value)


def load_config(path: str | Path | None) -> AppConfig:
    cfg = AppConfig()
    if path is None:
        return cfg
    p = Path(path)
    if not p.exists():
        return cfg
    with p.open("rb") as fh:
        _apply(cfg, tomllib.load(fh))
    if cfg.language not in LANGUAGES:
        raise ValueError(f"language must be one of {', '.join(LANGUAGES)}, not {cfg.language!r}")
    return cfg

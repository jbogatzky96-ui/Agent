"""Always-on-top overlay window (PyQt6). The engine runs in another thread and talks to it via Qt signals."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from html import escape

from typing import Callable

from PyQt6.QtCore import QObject, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .config import LANGUAGES, UIConfig
from .context import NOTES_NAME, SUPPORTED, ContextStore
from .llm import AnswerStats

STATUS_COLORS = {"listening": "#3fb950", "answering": "#58a6ff", "error": "#f85149"}
SPEAKER_COLORS = ["#79c0ff", "#d2a8ff"]
CARD_STYLES = {
    "question": ("FRAGE", "#ffd479"),
    "info": ("INFO", "#58a6ff"),
    "answer": ("ANTWORT", "#3fb950"),
}
MAX_CARDS = 200
MAX_TRANSCRIPT_LINES = 300

STYLE = """
#panel { background: #16181d; }
QLabel { color: #e6edf3; }
#title { color: #8b949e; font-weight: 600; }
#hint, #meta, #section, #empty { color: #8b949e; }
#section { font-size: 9pt; }
QScrollArea, #feed { background: transparent; border: none; }
QTextBrowser { background: rgba(255,255,255,8); border: none; border-radius: 6px; color: #e6edf3; padding: 4px; }
QSplitter::handle { background: rgba(255,255,255,25); height: 1px; }
QProgressBar { background: rgba(255,255,255,20); border: none; border-radius: 3px; max-height: 6px; }
QPushButton#jump { background: #58a6ff; color: #0d1117; border: none; border-radius: 10px; padding: 3px 10px;
                   font-weight: 600; }
QPushButton#ctx { background: rgba(255,255,255,18); color: #e6edf3; border: none; border-radius: 6px; padding: 3px 9px; }
QPushButton#ctx:hover { background: rgba(255,255,255,32); }
QComboBox { background: rgba(255,255,255,18); color: #e6edf3; border: none; border-radius: 6px; padding: 3px 8px; }
QComboBox:disabled { color: #8b949e; }
QComboBox QAbstractItemView { background: #16181d; color: #e6edf3; selection-background-color: #30363d; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: rgba(255,255,255,50); border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


class QtSink(QObject):
    """Implements engine.UiSink. Signals emitted from the engine thread are queued onto the GUI thread."""

    status_sig = pyqtSignal(str, str)
    utterance_sig = pyqtSignal(str, str)
    partial_sig = pyqtSignal(str, str)
    levels_sig = pyqtSignal(dict)
    card_start_sig = pyqtSignal(int, str, str)
    card_delta_sig = pyqtSignal(int, str)
    card_done_sig = pyqtSignal(int, object, str)
    session_sig = pyqtSignal(str, str)
    protocol_sig = pyqtSignal(str)
    toggle_sig = pyqtSignal()

    def session(self, state: str, detail: str = "") -> None:
        self.session_sig.emit(state, detail)

    def protocol_saved(self, path: str) -> None:
        self.protocol_sig.emit(path)

    def status(self, state: str, detail: str = "") -> None:
        self.status_sig.emit(state, detail)

    def utterance(self, speaker: str, text: str) -> None:
        self.utterance_sig.emit(speaker, text)

    def partial(self, speaker: str, text: str) -> None:
        self.partial_sig.emit(speaker, text)

    def levels(self, levels: dict[str, float]) -> None:
        self.levels_sig.emit(levels)

    def card_start(self, card_id: int, kind: str, title: str) -> None:
        self.card_start_sig.emit(card_id, kind, title)

    def card_delta(self, card_id: int, text: str) -> None:
        self.card_delta_sig.emit(card_id, text)

    def card_done(self, card_id: int, stats: AnswerStats | None, error: str = "") -> None:
        self.card_done_sig.emit(card_id, stats, error)


class Card(QFrame):
    def __init__(self, kind: str, title: str) -> None:
        super().__init__()
        label, color = CARD_STYLES.get(kind, ("INFO", "#58a6ff"))
        self.setStyleSheet(
            f"Card {{ background: rgba(255,255,255,10); border-left: 3px solid {color}; border-radius: 6px; }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(2)
        head = QLabel(
            f'<span style="color:#8b949e">{datetime.now():%H:%M:%S}</span> '
            f'<b style="color:{color}">{label}</b> {escape(title)}'
        )
        head.setWordWrap(True)
        self.body = QLabel("")
        self.body.setTextFormat(Qt.TextFormat.MarkdownText)
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.meta = QLabel("", objectName="meta")
        self.meta.hide()
        layout.addWidget(head)
        layout.addWidget(self.body)
        layout.addWidget(self.meta)
        self.text = ""

    def append(self, text: str) -> None:
        self.text += text
        # Markdown joins single line breaks into one paragraph; the model means them as breaks.
        self.body.setText(re.sub(r"(?<!\n)\n(?!\n)", "\n\n", self.text))

    def finish(self, stats: AnswerStats | None, error: str) -> None:
        if error:
            self.append(f"\n\n*{error}*")
        elif stats:
            first = f"{stats.first_token_s:.1f}s" if stats.first_token_s is not None else "–"
            refused = " · vom Modell abgelehnt" if stats.refused else ""
            entry = f"{stats.model} {first}{refused}"
            self.meta.setText(f"{self.meta.text()} · {entry}" if self.meta.text() else entry)
            self.meta.show()


DIALOG_STYLE = """
QDialog { background: #16181d; }
QLabel { color: #e6edf3; }
QLabel#hint { color: #8b949e; }
QPlainTextEdit, QListWidget { background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; }
QPushButton { background: rgba(255,255,255,18); color: #e6edf3; border: none; border-radius: 6px; padding: 5px 12px; }
QPushButton:hover { background: rgba(255,255,255,32); }
QPushButton#primary { background: #238636; }
QPushButton#primary:hover { background: #2ea043; }
"""


class ContextDialog(QDialog):
    """Edit the call context: free text (outline, agenda, notes) plus documents in the context folder."""

    def __init__(self, parent: QWidget, store: ContextStore) -> None:
        super().__init__(parent)
        self.store = store
        self.setWindowTitle("Kontext für diesen Call")
        self.setStyleSheet(DIALOG_STYLE)
        self.resize(560, 620)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Gliederung, Agenda oder Notizen</b>"))
        hint = QLabel(
            "Einfach einfügen, z. B. die Gliederung, über die gesprochen wird, Ziele, Zahlen, deine Position. "
            "Der Agent nutzt das für jede Karte und Antwort.",
            objectName="hint",
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.notes = QPlainTextEdit(store.notes())
        self.notes.setPlaceholderText("1. Einleitung\n2. Theoretischer Rahmen\n   2.1 ...\n3. Methode\n...")
        layout.addWidget(self.notes, 3)

        layout.addWidget(QLabel("<b>Dokumente</b> (PDF, Word, Markdown, Text)"))
        self.files = QListWidget()
        layout.addWidget(self.files, 1)
        row = QHBoxLayout()
        add = QPushButton("Dateien hinzufügen …")
        add.clicked.connect(self._add_files)
        remove = QPushButton("Entfernen")
        remove.clicked.connect(self._remove_selected)
        folder = QPushButton("Ordner öffnen")
        folder.clicked.connect(self._open_folder)
        row.addWidget(add)
        row.addWidget(remove)
        row.addWidget(folder)
        row.addStretch(1)
        layout.addLayout(row)

        tip = QLabel("Tipp: Dateien kannst du auch direkt auf das Hauptfenster ziehen.", objectName="hint")
        layout.addWidget(tip)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Abbrechen")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Übernehmen", objectName="primary")
        ok.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(ok)
        layout.addLayout(buttons)
        self._refresh()

    def _refresh(self) -> None:
        self.files.clear()
        for path in self.store.files():
            if path.name.lower() != NOTES_NAME:  # edited in the text field above
                self.files.addItem(path.relative_to(self.store.dir).as_posix())

    def _add_files(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED))
        paths, _ = QFileDialog.getOpenFileNames(self, "Dokumente hinzufügen", "", f"Dokumente ({patterns})")
        if paths:
            self.store.add_files(paths)
            self._refresh()

    def _remove_selected(self) -> None:
        for item in self.files.selectedItems():
            self.store.remove(item.text())
        self._refresh()

    def _open_folder(self) -> None:
        self.store.dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.store.dir.resolve())))

    def accept(self) -> None:
        self.store.save_notes(self.notes.toPlainText())
        super().accept()


class Overlay(QWidget):
    def __init__(
        self,
        cfg: UIConfig,
        sink: QtSink,
        store: ContextStore | None = None,
        on_context_changed: Callable[[], str] | None = None,
        on_start_stop: Callable[[], None] | None = None,
        on_mode_changed: Callable[[str], None] | None = None,
        mode: str = "meeting",
        on_language_changed: Callable[[str], None] | None = None,
        language: str = "de",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.store = store
        self.on_context_changed = on_context_changed
        self.on_start_stop = on_start_stop
        self.on_mode_changed = on_mode_changed
        self.on_language_changed = on_language_changed
        self._session_state = "idle"
        self._quit_when_idle = False
        self._protocol_path: str | None = None
        self._lines: list[str] = []
        self._partials: dict[str, str] = {}
        self._speaker_colors: dict[str, str] = {}
        self._meters: dict[str, QProgressBar] = {}
        self._cards: dict[int, Card] = {}
        self._follow = True
        self._unseen = 0

        self.setWindowTitle("Call Assistant")
        # Normal Windows frame: title bar with minimize / maximize / close, resizable at the edges,
        # taskbar entry so a minimized window can be restored. Stays on top of the call window.
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowOpacity(cfg.opacity)
        self.setMinimumSize(320, 300)
        self.resize(cfg.width, cfg.height)
        self.setFont(QFont("Segoe UI", cfg.font_size))
        self.setStyleSheet(STYLE)

        panel = QFrame(objectName="panel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(panel)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 10, 14, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.dot = QLabel("●")
        self.title = QLabel("Call Assistant", objectName="title")
        self.state_label = QLabel("", objectName="hint")
        header.addWidget(self.dot)
        header.addWidget(self.title)
        header.addWidget(self.state_label, 1)
        self.mode_box = QComboBox()
        self.mode_box.addItem("Meeting", "meeting")
        self.mode_box.addItem("Interview-Übung", "practice")
        self.mode_box.setToolTip("Meeting: schnelle Live-Hilfe im Gespräch\n"
                                 "Interview-Übung: eine KI fragt, du bekommst zu jeder Frage eine ausführliche Musterantwort")
        self.mode_box.setCurrentIndex(max(0, self.mode_box.findData(mode)))
        self.mode_box.currentIndexChanged.connect(self._mode_selected)
        self.mode_box.setVisible(on_mode_changed is not None)
        self.start_button = QPushButton("▶ Start", objectName="start")
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.clicked.connect(lambda: self.on_start_stop and self.on_start_stop())
        self.start_button.setVisible(on_start_stop is not None)
        header.addWidget(self.start_button)
        self.ctx_button = QPushButton("Kontext", objectName="ctx")
        self.ctx_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ctx_button.clicked.connect(self.open_context_dialog)
        self.ctx_button.setVisible(store is not None)
        header.addWidget(self.ctx_button)
        layout.addLayout(header)

        self.lang_box = QComboBox()
        for code, spec in LANGUAGES.items():
            self.lang_box.addItem(spec["label"], code)
        self.lang_box.setToolTip(
            "Sprache des Gesprächs und der Antworten.\n"
            "Deutsch/English: genaueste Erkennung.\n"
            "Auto: erkennt Deutsch und Englisch gemischt, antwortet in der Sprache der Frage."
        )
        self.lang_box.setCurrentIndex(max(0, self.lang_box.findData(language)))
        self.lang_box.currentIndexChanged.connect(
            lambda _i: self.on_language_changed and self.on_language_changed(self.lang_box.currentData())
        )
        self.lang_box.setVisible(on_language_changed is not None)
        settings = QHBoxLayout()
        for text, box, callback in (("Modus", self.mode_box, on_mode_changed), ("Sprache", self.lang_box, on_language_changed)):
            if callback is not None:
                settings.addWidget(QLabel(text, objectName="meta"))
                settings.addWidget(box)
        settings.addStretch(1)
        layout.addLayout(settings)

        self.meter_row = QHBoxLayout()
        self.meter_row.setSpacing(8)
        layout.addLayout(self.meter_row)

        # --- card feed (scrollable, newest at the bottom, follows unless the user scrolled up) ---
        feed_box = QWidget()
        feed_layout = QVBoxLayout(feed_box)
        feed_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        feed = QWidget(objectName="feed")
        self.cards_layout = QVBoxLayout(feed)
        self.cards_layout.setContentsMargins(0, 0, 4, 0)
        self.cards_layout.setSpacing(6)
        self.empty_label = QLabel("", objectName="empty")
        self.empty_label.setWordWrap(True)
        self.cards_layout.addWidget(self.empty_label)
        self.cards_layout.addStretch(1)
        self.scroll.setWidget(feed)
        feed_layout.addWidget(self.scroll, 1)

        self.jump = QPushButton("", objectName="jump")
        self.jump.setCursor(Qt.CursorShape.PointingHandCursor)
        self.jump.clicked.connect(self._jump_to_latest)
        self.jump.hide()
        feed_layout.addWidget(self.jump, 0, Qt.AlignmentFlag.AlignHCenter)

        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(self._on_scrolled)
        bar.rangeChanged.connect(self._on_range_changed)

        # --- transcript ---
        transcript_box = QWidget()
        transcript_layout = QVBoxLayout(transcript_box)
        transcript_layout.setContentsMargins(0, 4, 0, 0)
        transcript_layout.addWidget(QLabel("TRANSKRIPT", objectName="section"))
        self.transcript_view = QTextBrowser()
        transcript_layout.addWidget(self.transcript_view, 1)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(feed_box)
        splitter.addWidget(transcript_box)
        splitter.setSizes([cfg.height * 68 // 100, cfg.height * 32 // 100])
        layout.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.meta_label = QLabel(f"{cfg.hotkey_toggle.upper()} ein-/ausblenden", objectName="meta")
        footer.addWidget(self.meta_label, 1)
        self.protocol_button = QPushButton("Protokoll öffnen", objectName="ctx")
        self.protocol_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.protocol_button.clicked.connect(self.open_protocol)
        self.protocol_button.hide()
        footer.addWidget(self.protocol_button)
        layout.addLayout(footer)

        sink.status_sig.connect(self.on_status)
        sink.utterance_sig.connect(self.on_utterance)
        sink.partial_sig.connect(self.on_partial)
        sink.levels_sig.connect(self.on_levels)
        sink.card_start_sig.connect(self.on_card_start)
        sink.card_delta_sig.connect(self.on_card_delta)
        sink.card_done_sig.connect(self.on_card_done)
        sink.session_sig.connect(self.on_session)
        sink.protocol_sig.connect(self.on_protocol)
        sink.toggle_sig.connect(self.toggle)
        self.on_session("idle", "Bereit")
        self.setAcceptDrops(store is not None)

    # ---- feed scrolling ------------------------------------------------------------------------

    def _on_scrolled(self, value: int) -> None:
        bar = self.scroll.verticalScrollBar()
        self._follow = value >= bar.maximum() - 8
        if self._follow:
            self._unseen = 0
            self.jump.hide()

    def _on_range_changed(self, _min: int, maximum: int) -> None:
        if self._follow:
            self.scroll.verticalScrollBar().setValue(maximum)

    def _jump_to_latest(self) -> None:
        self._follow = True
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ---- helpers -------------------------------------------------------------------------------

    def _color(self, speaker: str) -> str:
        if speaker not in self._speaker_colors:
            self._speaker_colors[speaker] = SPEAKER_COLORS[len(self._speaker_colors) % len(SPEAKER_COLORS)]
        return self._speaker_colors[speaker]

    def _render_transcript(self) -> None:
        bar = self.transcript_view.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4  # don't yank the view while the user scrolls back
        partial = [
            f'<span style="color:{self._color(s)}">{escape(s)}:</span> <i style="color:#8b949e">{escape(t)} …</i>'
            for s, t in self._partials.items()
            if t
        ]
        self.transcript_view.setHtml("<br>".join(self._lines + partial))
        if at_bottom:
            bar.setValue(bar.maximum())

    # ---- slots ---------------------------------------------------------------------------------

    def on_status(self, state: str, detail: str) -> None:
        self.dot.setStyleSheet(f"color: {STATUS_COLORS.get(state, '#8b949e')};")
        self.state_label.setText(detail)

    def on_card_start(self, card_id: int, kind: str, title: str) -> None:
        self.empty_label.hide()
        card = Card(kind, title)
        self._cards[card_id] = card
        self.cards_layout.insertWidget(self.cards_layout.count() - 1, card)  # before the stretch
        while len(self._cards) > MAX_CARDS:
            oldest = min(self._cards)
            self._cards.pop(oldest).deleteLater()
        if not self._follow:
            self._unseen += 1
            self.jump.setText(f"↓ {self._unseen} neue Karte{'n' if self._unseen > 1 else ''}")
            self.jump.show()

    def on_card_delta(self, card_id: int, text: str) -> None:
        if card := self._cards.get(card_id):
            card.append(text)

    def on_card_done(self, card_id: int, stats: AnswerStats | None, error: str) -> None:
        if card := self._cards.get(card_id):
            card.finish(stats, error)
        if stats:
            first = f"{stats.first_token_s:.1f}s" if stats.first_token_s is not None else "–"
            self.meta_label.setText(f"Letzte Karte: {stats.model} · erste Worte nach {first}")

    def on_utterance(self, speaker: str, text: str) -> None:
        self._partials.pop(speaker, None)
        self._lines.append(f'<span style="color:{self._color(speaker)}"><b>{escape(speaker)}:</b></span> {escape(text)}')
        del self._lines[:-MAX_TRANSCRIPT_LINES]
        self._render_transcript()

    def on_partial(self, speaker: str, text: str) -> None:
        self._partials[speaker] = text
        self._render_transcript()

    def on_levels(self, levels: dict) -> None:
        for name, level in levels.items():
            if name not in self._meters:
                label = QLabel(name, objectName="meta")
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setTextVisible(False)
                bar.setStyleSheet(f"QProgressBar::chunk {{ background: {self._color(name)}; border-radius: 3px; }}")
                self.meter_row.addWidget(label)
                self.meter_row.addWidget(bar, 1)
                self._meters[name] = bar
            # Speech RMS is typically 0.01-0.2; a square-root curve makes quiet input visible.
            self._meters[name].setValue(min(100, int((level ** 0.5) * 220)))

    # ---- session ------------------------------------------------------------------------------

    def _mode_selected(self, _index: int) -> None:
        mode = self.mode_box.currentData()
        if self.on_mode_changed:
            self.on_mode_changed(mode)
        if self._session_state == "idle" and not self._cards:
            self.on_session("idle", "Bereit")  # refresh the hint text for the selected mode

    def _clear(self) -> None:
        for card in self._cards.values():
            card.deleteLater()
        self._cards.clear()
        self._lines.clear()
        self._partials.clear()
        self.transcript_view.clear()
        self._unseen = 0
        self._follow = True
        self.jump.hide()
        self.empty_label.show()

    def on_session(self, state: str, detail: str) -> None:
        self._session_state = state
        hk_start = self.cfg.hotkey_start_stop.upper()
        self.mode_box.setEnabled(state == "idle")  # mode and language can only change between sessions
        self.lang_box.setEnabled(state == "idle")
        practice = self.mode_box.currentData() == "practice"
        if state == "running":
            self._clear()  # a new session starts with an empty feed; the last one is in its protocol
            self.empty_label.setText(
                "Übung läuft. Zu jeder Frage der Interview-KI erscheint eine Musterantwort."
                if practice else
                "Aufnahme läuft. Karten erscheinen, sobald im Gespräch etwas Relevantes fällt.\n"
                f"{self.cfg.hotkey_answer.upper()} = ausführliche Antwort jetzt."
            )
            self.start_button.setText("■ Stopp")
            self.start_button.setStyleSheet("background: #da3633; color: white;")
            self.start_button.setEnabled(True)
            self.on_status("listening", detail)
        elif state == "saving":
            self.start_button.setText("Speichere …")
            self.start_button.setEnabled(False)
            self.on_status("answering", detail)
        else:
            self.start_button.setText("▶ Start")
            self.start_button.setStyleSheet("background: #238636; color: white;")
            self.start_button.setEnabled(True)
            self.dot.setStyleSheet("color: #8b949e;")
            self.state_label.setText(detail)
            for bar in self._meters.values():
                bar.setValue(0)
            if not self._cards:
                self.empty_label.setText(
                    "Interview-Übung: Stellenanzeige und Lebenslauf über „Kontext“ hinzufügen, die Interview-KI "
                    "(z. B. ChatGPT im Sprachmodus) über die Lautsprecher fragen lassen und ▶ Start drücken. "
                    "Zu jeder Frage erscheint eine Musterantwort, nach Stopp ein Übungsprotokoll."
                    if practice else
                    f"Bereit, es wird nichts aufgenommen. Klicke auf ▶ Start (oder {hk_start}), "
                    "sobald das Gespräch beginnt. Stopp beendet die Aufnahme und speichert das Protokoll."
                )
            if self._quit_when_idle:
                QApplication.quit()

    def on_protocol(self, path: str) -> None:
        self._protocol_path = path
        self.protocol_button.show()
        self.meta_label.setText(f"Protokoll: {path}")
        self.meta_label.setToolTip(path)

    def open_protocol(self) -> None:
        if self._protocol_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._protocol_path).resolve())))

    def closeEvent(self, event) -> None:
        # Closing during a session first stops it, so the protocol is written before the app exits.
        if self._session_state in ("running", "saving"):
            event.ignore()
            self._quit_when_idle = True
            if self._session_state == "running" and self.on_start_stop:
                self.on_start_stop()
            self.state_label.setText("Beende … Protokoll wird gespeichert")
            return
        event.accept()

    # ---- context -----------------------------------------------------------------------------

    def set_context_summary(self, summary: str) -> None:
        n_files = summary.split(" ", 1)[0]
        self.ctx_button.setText(f"Kontext ({n_files})")
        self.ctx_button.setToolTip(f"{summary}\nGliederung, Notizen und Dokumente für diesen Call bearbeiten")

    def _reload_context(self, message: str) -> None:
        if self.on_context_changed:
            self.set_context_summary(self.on_context_changed())
        self.state_label.setText(message)

    def open_context_dialog(self) -> None:
        if not self.store:
            return
        dialog = ContextDialog(self, self.store)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        # files may have been added or removed even when the dialog was cancelled
        self._reload_context("Kontext aktualisiert" if accepted else "Höre zu")

    def add_context_files(self, paths: list[str]) -> list[str]:
        added = self.store.add_files(paths) if self.store else []
        if added:
            self._reload_context(f"Kontext ergänzt: {', '.join(added)}")
        return added

    def dragEnterEvent(self, event) -> None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if any(u.isLocalFile() and u.toLocalFile().lower().endswith(tuple(SUPPORTED)) for u in urls):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.add_context_files([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])
        event.acceptProposedAction()

    # ---- window ------------------------------------------------------------------------------

    def toggle(self) -> None:
        """Hotkey: hide when visible, otherwise bring back (also from minimized) without stealing focus."""
        if self.isVisible() and not self.isMinimized():
            self.hide()
        else:
            self.showNormal()
            self.raise_()

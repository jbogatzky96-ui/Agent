"""Reading stability of the card feed: the text you read must not move on its own."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PyQt6.QtWidgets")

from call_assistant.config import UIConfig  # noqa: E402
from call_assistant.overlay import Overlay, QtSink  # noqa: E402

LONG = "Das ist ein ziemlich langer Satz, der eine Antwort zum Ablesen simuliert. " * 12


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def overlay(app):
    o = Overlay(UIConfig(), QtSink())
    o.resize(480, 600)
    o.show()
    app.processEvents()
    yield o
    o.hide()


def settle(app, o):
    o._render_cards()
    app.processEvents()
    o._flush_layout()


def screen_y(o, card):
    return card.y() - o.scroll.verticalScrollBar().value()


def add(o, app, card_id, kind, text=LONG):
    o.on_card_start(card_id, kind, f"Karte {card_id}")
    o.on_card_delta(card_id, text)
    settle(app, o)
    return o._cards[card_id]


def test_new_card_is_shown_from_its_top_and_does_not_follow_its_growth(app, overlay):
    for i in range(1, 4):
        add(overlay, app, i, "question")
    card = overlay._cards[3]
    assert abs(screen_y(overlay, card)) <= 6  # top of the newest card at the top of the view
    before = overlay.scroll.verticalScrollBar().value()
    overlay.on_card_delta(3, LONG * 2)  # the card keeps streaming
    settle(app, overlay)
    assert overlay.scroll.verticalScrollBar().value() == before


def test_growth_above_the_reading_position_is_compensated(app, overlay):
    for i in range(1, 5):
        add(overlay, app, i, "question")
    bar = overlay.scroll.verticalScrollBar()
    overlay._scroll_to(overlay._cards[3].y())  # reading card 3
    overlay._on_scrolled(bar.value())
    pos = screen_y(overlay, overlay._cards[3])
    overlay.on_card_delta(1, "\n\n**▸ Ausführlich zum Ablesen:**\n\n" + LONG * 2)  # second stage in an older card
    settle(app, overlay)
    assert screen_y(overlay, overlay._cards[3]) == pos


def test_new_cards_while_reading_older_ones_only_show_the_jump_button(app, overlay):
    for i in range(1, 5):
        add(overlay, app, i, "question")
    bar = overlay.scroll.verticalScrollBar()
    overlay._scroll_to(0)
    overlay._on_scrolled(0)  # the user scrolled back to the first card
    assert not overlay._follow
    pos = screen_y(overlay, overlay._cards[1])
    add(overlay, app, 5, "question")
    add(overlay, app, 6, "info")
    assert screen_y(overlay, overlay._cards[1]) == pos
    assert overlay.jump.isVisibleTo(overlay) and "2 neue Karten" in overlay.jump.text()
    overlay._jump_to_latest()
    assert abs(screen_y(overlay, overlay._cards[5])) <= 6  # jumps to the first unseen card
    assert not overlay.jump.isVisibleTo(overlay)


def test_info_card_does_not_pull_away_from_a_question(app, overlay):
    add(overlay, app, 1, "question")
    q = overlay._cards[1]
    pos = screen_y(overlay, q)
    add(overlay, app, 2, "info")
    assert screen_y(overlay, q) == pos
    assert overlay.jump.isVisibleTo(overlay)


def test_reading_pause_stops_automatic_scrolling(app, overlay):
    add(overlay, app, 1, "question")
    overlay.pause_button.setChecked(True)
    pos = screen_y(overlay, overlay._cards[1])
    add(overlay, app, 2, "question")
    add(overlay, app, 3, "question")
    assert screen_y(overlay, overlay._cards[1]) == pos
    assert "2 neue Karten" in overlay.jump.text()
    assert overlay.pause_button.text() == "▶ Weiter"


def test_transcript_keeps_position_when_scrolled_back(app, overlay):
    for i in range(80):
        overlay.on_utterance("Gegenüber", f"Satz Nummer {i} mit etwas Inhalt")
    app.processEvents()
    bar = overlay.transcript_view.verticalScrollBar()
    assert bar.value() == bar.maximum()  # follows while at the bottom
    bar.setValue(bar.maximum() // 3)
    pos = bar.value()
    overlay.on_partial("Gegenüber", "neues Wort")
    overlay.on_utterance("Gegenüber", "noch ein Satz")
    app.processEvents()
    assert bar.value() == pos

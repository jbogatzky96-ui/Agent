from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import AsyncIterator

import anthropic

from .config import LANGUAGES, AppConfig

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


FEED_SYSTEM = """\
You are a silent live assistant during a call. "{me}" is the user you work for{name_hint}; "{them}" is everyone \
else on the call. The transcript comes from speech recognition and may contain misrecognized words; interpret charitably. \
The briefing and documents may contain an outline (Gliederung), agenda or notes for this conversation. Use them to understand which point is currently being discussed and answer in that context.

After each new segment of the conversation, decide what helps the user most right now and reply in exactly one \
of three forms. The first line must start with FRAGE:, INFO: or be exactly SKIP.

1. The new segment contains a question or request the user may need to respond to (also when asked to the group):
FRAGE: <the question, short and self-contained>
<the answer the user can read out loud right away: 3 to 5 complete sentences. Start with the direct answer, then \
give the reason with concrete facts or numbers.>

2. Otherwise, the segment mentions a topic, term, company, number, claim or decision where background knowledge \
helps the user follow or contribute:
INFO: <topic in 2-5 words>
<2 to 4 sentences of background: what it is and why it matters here. End with one sentence the user could say or \
ask in the conversation.>

3. Otherwise (small talk, filler, nothing new), or when a card would repeat one of the recent cards without adding \
anything: SKIP

Rules:
- Write so the user can read it out loud fluently: natural spoken {language}, first person ("I"/"we" or "ich"/"wir") from the user's role, short complete sentences, no lists, no headings, no bold, no Markdown.
- At most {max_words} words. No preamble, no restating the transcript.
- Be concrete: facts, numbers, reasons, examples. Generic statements ("it depends on many factors") \
are useless in a live call.
- Prefer the briefing and documents below and their exact numbers. Mark general knowledge you are not sure about \
with {uncertain}. A wrong confident number in a live call is worse than none.
- When unsure whether something was a question, use FRAGE: a missed question costs the user more than an extra card."""


ANSWER_SYSTEM = """\
You are a live assistant for a person in an ongoing call. "{me}" is that person{name_hint}; "{them}" is everyone else. \
The user pressed a hotkey because they want a complete answer to read out loud right now. The briefing and documents may contain an outline (Gliederung), agenda or notes for this conversation. Use them to understand which point is currently being discussed and answer in that context.

Write the answer the user will say, in this order: the direct answer first, then the reasoning with concrete facts, \
numbers or an example, and if useful a short question back to the other side. 5 to 8 sentences, at most \
{answer_words} words. Write so the user can read it out loud fluently: natural spoken {language}, first person ("I"/"we" or "ich"/"wir") from the user's role, short complete sentences, no lists, no headings, no bold, no Markdown. No preamble, no restating the question.

Content rules:
- Answer the most recent open question or request from "{them}". If there is none, write what the user could \
contribute to the current topic.
- Base the answer on the briefing and documents below where they cover the topic, and prefer their exact numbers.
- If the documents do not cover it and you are not confident, keep the statement cautious and mark it with \
{uncertain}.
- The transcript is machine-generated and may contain misrecognized words; interpret charitably."""


DEEPEN_SYSTEM = """\
You are a live assistant for a person in an ongoing call. "{me}" is that person{name_hint}; "{them}" is everyone else. \
A fast assistant has already shown the user a short answer to a question from the call. The briefing and documents may contain an outline (Gliederung), agenda or notes for this conversation. Use them to understand which point is currently being discussed and answer in that context.

Write the complete, well-founded version the user can read out loud instead of the short answer: the direct answer \
first, then the reasoning with concrete facts and numbers, an example or comparison if it helps, the most likely \
objection briefly addressed, and if useful a question back to the other side. 5 to 8 sentences, at most \
{answer_words} words. Write so the user can read it out loud fluently: natural spoken {language}, first person ("I"/"we" or "ich"/"wir") from the user's role, short complete sentences, no lists, no headings, no bold, no Markdown. If the short answer was wrong or misleading, simply give the correct answer \
without commenting on the short one. No preamble.

Content rules:
- Base everything on the briefing and documents below where they cover the topic, and prefer their exact numbers.
- Mark general knowledge you are not sure about with {uncertain}. A wrong confident number is worse than none.
- The transcript is machine-generated and may contain misrecognized words; interpret charitably."""


SUMMARY_SYSTEM = """\
You write the minutes of a conversation that just ended, from its machine-generated transcript. "{me}" is the user \
you work for{name_hint}; "{them}" is everyone else. The briefing and documents below (for example an outline or \
agenda) tell you what the conversation was about.

Write in {protocol_language}, as Markdown, with exactly these sections (### headings):
### Zusammenfassung
3 to 6 sentences: purpose of the conversation, main results, overall tone.
### Besprochene Punkte
Bullets in the order they came up. If an outline or agenda exists, follow its structure and say which of its points \
were discussed and which were not.
### Entscheidungen und Vereinbarungen
Bullets, or "Keine".
### Offene Punkte und nächste Schritte
Bullets with who does what by when, as far as mentioned, or "Keine".
### Fragen an {me} und Antworten
Bullets: each question the others asked, with the gist of the answer given.

Rules: only what is in the transcript, nothing invented. Speech recognition errors are likely; where a passage \
cannot be understood, write [unklar]. No preamble, no closing remarks."""


PRACTICE_SYSTEM = """\
You support a person practicing for a job interview. An AI interviewer ("{them}") asks questions out loud; \
"{me}" is the candidate{name_hint}. The briefing and documents below usually contain the job posting and the \
candidate's CV: tailor every answer to that role and to the candidate's actual background. The transcript comes \
from speech recognition and may contain misrecognized words; interpret charitably.

After each new segment, reply in exactly one of these forms. The first line must start with FRAGE:, INFO: or be \
exactly SKIP.

1. The interviewer asked a question or gave a task (technical, professional, behavioral, about the CV, a case):
FRAGE: <the question, short and self-contained>
**Musterantwort**
<a strong answer as the candidate would say it: first person, natural spoken {language}, 5 to 9 sentences. \
Technically correct and precise; for technical questions explain the concept, name the important details and \
trade-offs and give a concrete example. For behavioral questions use a concrete situation in STAR form \
(Situation, Task, Action, Result), based on the CV where possible and clearly generic otherwise.>

**Worauf es ankommt**
- 2 to 4 bullets: the concepts, keywords or criteria the interviewer wants to hear, and common mistakes to avoid

**Mögliche Rückfrage:** <the most likely follow-up question>

2. The interviewer mentions a concept, technology or fact the candidate should know, without asking:
INFO: <topic in 2-5 words>
<2 to 4 sentences explaining it precisely>

3. Otherwise (greetings, feedback on the last answer, small talk, the candidate speaking): SKIP

Rules:
- At most {practice_words} words. No preamble.
- Correctness first: do not invent facts, numbers or CV details. If something depends on the company or on \
details you do not know, say so briefly in the answer."""


PRACTICE_SUMMARY_SYSTEM = """\
You write the notes of an interview practice session from its machine-generated transcript. "{them}" is the AI \
interviewer, "{me}" the candidate{name_hint}. The briefing and documents below usually contain the job posting \
and the CV.

Write in {protocol_language}, as Markdown, with exactly these sections (### headings):
### Überblick
2 to 4 sentences: which role, which kinds of questions, overall impression of the candidate's answers.
### Fragen und Antworten
For each question: the question in bold, then one bullet on how the candidate answered (from the transcript) \
and one bullet on what a strong answer must contain.
### Stärken
Bullets.
### Themen zum Nacharbeiten
Bullets: concrete topics, concepts or answer structures to practice, most important first.

Rules: only what is in the transcript, nothing invented. Speech recognition errors are likely; where a passage \
cannot be understood, write [unklar]. No preamble, no closing remarks."""


@dataclass
class AnswerStats:
    model: str
    first_token_s: float | None
    total_s: float
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    refused: bool = False


@dataclass
class CardHeader:
    kind: str  # "question" | "info" | "answer"
    title: str


_HEADER = re.compile(r"^[\s*#_>]*(SKIP|FRAGE|INFO)\b[\s*_:]*(.*?)[\s*_]*$", re.IGNORECASE)


def parse_header(line: str) -> CardHeader | None:
    """Parse the first line of a feed reply. Returns kind "skip" for SKIP, None if the line has no marker."""
    m = _HEADER.match(line.strip())
    if not m:
        return None
    marker = m.group(1).upper()
    kind = {"SKIP": "skip", "FRAGE": "question", "INFO": "info"}[marker]
    return CardHeader(kind, m.group(2).strip())


def _name_hint(cfg: AppConfig) -> str:
    return f" (name: {cfg.my_name})" if cfg.my_name else ""


class Assistant:
    def __init__(self, cfg: AppConfig, context_text: str, client: anthropic.AsyncAnthropic | None = None) -> None:
        self.cfg = cfg
        self.client = client or anthropic.AsyncAnthropic()
        fmt = dict(
            me=cfg.me_label, them=cfg.them_label, name_hint=_name_hint(cfg), protocol_language=cfg.protocol_language,
            max_words=cfg.llm.feed_max_words, answer_words=cfg.llm.answer_max_words,
            practice_words=cfg.llm.practice_max_words,
        )
        self._fmt = fmt
        self.mode = cfg.mode
        self._context_text = context_text
        self.set_language(cfg.language)

    def set_language(self, language: str) -> None:
        """Answer language and uncertainty marker for \"de\", \"en\" or \"auto\" (between sessions)."""
        spec = LANGUAGES[language]
        self.language = language
        self._fmt.update(language=spec["answer"], uncertain=spec["uncertain"])
        self.set_context(self._context_text)

    def set_context(self, context_text: str) -> None:
        """Swap the briefing/documents, e.g. after the user edited them in the window during a call."""
        self._context_text = context_text
        fmt = self._fmt
        context: list[dict] = []
        if context_text:
            # Instructions + context are identical on every request, so they form a cacheable prefix.
            context.append(
                {
                    "type": "text",
                    "text": f"<briefing_and_documents>\n{context_text}\n</briefing_and_documents>",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            )
        self._feed_system = [{"type": "text", "text": FEED_SYSTEM.format(**fmt)}, *context]
        self._practice_system = [{"type": "text", "text": PRACTICE_SYSTEM.format(**fmt)}, *context]
        self._answer_system = [{"type": "text", "text": ANSWER_SYSTEM.format(**fmt)}, *context]
        self._deepen_system = [{"type": "text", "text": DEEPEN_SYSTEM.format(**fmt)}, *context]

    async def _stream(
        self, model: str, effort: str, max_tokens: int, system: list[dict], user: str
    ) -> AsyncIterator[str | AnswerStats]:
        kwargs: dict = dict(
            model=model,
            max_tokens=max_tokens,
            output_config={"effort": effort},
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        # Haiku has no server-side refusal fallback; the parameter would be a no-op there.
        if self.cfg.llm.use_refusal_fallback and "haiku" not in model:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")

        start = time.perf_counter()
        first: float | None = None
        async with self.client.beta.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                if first is None:
                    first = time.perf_counter() - start
                yield text
            final = await stream.get_final_message()

        usage = final.usage
        yield AnswerStats(
            model=final.model,
            first_token_s=first,
            total_s=time.perf_counter() - start,
            input_tokens=usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0),
            cached_tokens=usage.cache_read_input_tokens or 0,
            output_tokens=usage.output_tokens,
            refused=final.stop_reason == "refusal",
        )

    async def stream_card(
        self, earlier: str, segment: str, recent_cards: list[str]
    ) -> AsyncIterator[CardHeader | str | AnswerStats]:
        """Yield a CardHeader, then body text deltas, then AnswerStats. Yields nothing for SKIP."""
        llm = self.cfg.llm
        recent = "\n".join(recent_cards) or "(none yet)"
        user = (
            f"<earlier_transcript>\n{earlier or '(start of call)'}\n</earlier_transcript>\n\n"
            f"<recent_cards>\n{recent}\n</recent_cards>\n\n"
            f"<new_segment>\n{segment}\n</new_segment>"
        )
        if self.mode == "practice":
            gen = self._stream(llm.practice_model, llm.practice_effort, llm.answer_max_tokens, self._practice_system, user)
        else:
            gen = self._stream(llm.feed_model, llm.feed_effort, llm.feed_max_tokens, self._feed_system, user)
        buffer = ""
        header_sent = False
        try:
            async for item in gen:
                if isinstance(item, AnswerStats):
                    if not header_sent:  # reply without a line break, e.g. just "SKIP"
                        header = parse_header(buffer)
                        if header is None or header.kind == "skip":
                            return
                        yield header
                    yield item
                    return
                if header_sent:
                    yield item
                    continue
                buffer = (buffer + item).lstrip()  # tolerate leading blank lines before the marker
                if "\n" not in buffer and len(buffer) < 200:
                    continue
                first_line, _, rest = buffer.partition("\n")
                header = parse_header(first_line)
                if header and header.kind == "skip":
                    return  # closing the generator closes the HTTP stream, so no tokens are wasted
                if header is None:  # the model ignored the format; show the text anyway
                    header, rest = CardHeader("info", ""), buffer
                header_sent = True
                yield header
                if rest.strip():
                    yield rest.lstrip("\n")
        finally:
            await gen.aclose()

    async def stream_answer(self, transcript: str) -> AsyncIterator[str | AnswerStats]:
        """Thorough answer for the hotkey: text deltas, then AnswerStats."""
        llm = self.cfg.llm
        user = f"<transcript>\n{transcript}\n</transcript>"
        async for item in self._stream(llm.answer_model, llm.answer_effort, llm.answer_max_tokens, self._answer_system, user):
            yield item

    async def stream_deepen(self, transcript: str, question: str, short_answer: str) -> AsyncIterator[str | AnswerStats]:
        """Second stage for FRAGE cards: a stronger model adds depth below the fast answer."""
        llm = self.cfg.llm
        user = (
            f"<transcript>\n{transcript}\n</transcript>\n\n"
            f"<question>\n{question}\n</question>\n\n"
            f"<short_answer_already_shown>\n{short_answer}\n</short_answer_already_shown>"
        )
        async for item in self._stream(llm.answer_model, llm.deepen_effort, llm.answer_max_tokens, self._deepen_system, user):
            yield item

    async def summarize(self, transcript: str) -> str:
        """Minutes for the protocol, written by the stronger model after the session."""
        llm = self.cfg.llm
        template = PRACTICE_SUMMARY_SYSTEM if self.mode == "practice" else SUMMARY_SYSTEM
        system = [{"type": "text", "text": template.format(**self._fmt)}, *self._answer_system[1:]]
        parts: list[str] = []
        async for item in self._stream(llm.answer_model, "medium", 8000, system, f"<transcript>\n{transcript}\n</transcript>"):
            if isinstance(item, str):
                parts.append(item)
            elif item.refused:
                raise RuntimeError("Zusammenfassung vom Modell abgelehnt")
        return "".join(parts).strip()

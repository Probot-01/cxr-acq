"""Four-state report reader N1 (T1.B1): report text -> state per (finding, zone) for contract C06.

States: POS, NEG, UNC (uncertain), UNM (not mentioned). UNM is never NEG.

Pipeline: ``read_report`` -> ``sections`` (FINDINGS and IMPRESSION) -> ``sentences`` -> clauses ->
state per finding (``label_sentence``; backend ``chexbert``, ``patterns`` or ``double``) -> zones
(``assign_zone``) -> one row per valid (finding, zone) pair (``aggregate``).
A sentence id is the position, from 0, in ``sentences(sections(raw))``.

Labels are made per clause, not per sentence (D-T1B1-1). Every word list and mapping is in
configs/shared/zones.yaml. Report text stays in memory: nothing here writes, logs or sends it, and
error messages name the study only. Without ``configure`` the real-run config is used, so missing
CheXbert weights raise an error instead of silently using another backend.
"""

from __future__ import annotations

import re
from collections import Counter, OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.config import load_config
from cxr.shared.zones import LEFT_ZONES, RIGHT_ZONES

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/shared/n1.yaml"
STATE_ORDER = ("UNM", "NEG", "UNC", "POS")          # later beats earlier (D8)
SIDES = {"right": RIGHT_ZONES, "left": LEFT_ZONES}
BOTH = frozenset(SIDES)


class UnmentionedError(ValueError):
    """A row claims more than the report says (for example NEG for a finding that is not mentioned)."""


# ---------------------------------------------------------------------------------------------
# settings and word lists
# ---------------------------------------------------------------------------------------------

class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class ChexbertSettings(_Strict):
    checkpoint: str
    bert_dir: str
    status: str = "NOT VERIFIED"
    sha256_original: str | None = None
    sha256_converted: str | None = None
    device: Literal["auto", "cpu", "cuda"] = "auto"
    batch_size: int = Field(32, ge=1)
    max_tokens: int = Field(512, ge=3)


class N1Settings(_Strict):
    backend: Literal["chexbert", "patterns", "double"]
    zones_file: str
    cache_size: int = Field(ge=0)
    chexbert: ChexbertSettings | None = None


class _RunConfig(BaseModel):
    """The ``settings`` block of a run config; the script checks the other keys."""

    settings: N1Settings


class Retrocardiac(_Strict):
    words: list[str]
    zone: str
    zone_if_right: str


class HeartWords(_Strict):
    finding: str
    size_subjects: list[str]
    plain_subjects: list[str]
    headings: list[str]
    not_subjects: list[str]
    enlarged: list[str]
    normal: list[str]
    unclear: list[str]
    no_change: list[str]
    followers: list[str]
    other_topic: list[str]


class Wording(_Strict):
    contrast: list[str]
    place: list[str]
    place_of_finding: list[str]
    linking: list[str]
    verbs: list[str]
    plural_verbs: list[str]
    no_subject: list[str]
    restart: list[str]
    negation_before: list[str]
    resolved_before: list[str]
    negation_after: list[str]
    none: list[str]
    short_verbs: list[str]
    seen: list[str]
    earlier: list[str]
    change: list[str]
    enlarge: list[str]
    now: list[str]
    no_change: list[str]
    no_change_followers: list[str]
    compared: list[str]
    compared_always: list[str]
    widespread: list[str]
    compared_never: list[str]
    not_compared: list[str]
    new: list[str]
    fillers: list[str]
    still_present: list[str]
    resolved: list[str]
    not_excluded_after: list[str]
    not_excluded_before: list[str]
    requests: list[str]
    follow_up: list[str]
    follow_up_requests: list[str]
    follow_up_change: list[str]
    follow_up_if_known: list[str]
    known_words: list[str]
    follow_up_not: list[str]
    uncertain_before: list[str]
    uncertain_after: list[str]
    if_any: list[str]
    versus: list[str]
    prior: list[str]
    followers: list[str]
    doubt_about_other: list[str]


class Ellipsis(_Strict):
    one: list[str]
    statement: list[str]
    glue: list[str]
    describing: list[str]
    not_subjects: list[str]
    other_subjects: list[str]


class Headers(_Strict):
    findings: list[str]
    impression: list[str]
    excluded: list[str]
    not_read: list[str]
    main_words: list[str]
    not_read_words: list[str]
    excluded_words: list[str]
    exam_title_words: list[str]
    sub_headings: list[str]
    finding_heading_words: list[str]
    side_headings: dict[str, str]
    ignored_lines: list[str]


class CountCondition(_Strict):
    name: str
    without: list[str]


class Lexicon(_Strict):
    """configs/shared/zones.yaml."""

    valid_pairs: dict[str, list[str]]
    level_zones: dict[str, dict[str, str]]
    level_words: dict[str, list[str]]
    side_words: dict[str, list[str]]
    side_level_words: dict[str, tuple[str, str]]
    retrocardiac: Retrocardiac
    location_links: list[str]
    whole_side_nouns: list[str]
    no_zone_phrases: list[str]
    no_zone_nouns: list[str]
    finding_terms: dict[str, list[str]]
    not_findings: list[str]
    heart: HeartWords
    wording: Wording
    ellipsis: Ellipsis
    normal_words: list[str]
    phrase_breakers: list[str]
    headers: Headers
    abbreviations: list[str]
    abbreviations_soft: list[str]
    imagenome_regions: dict[str, str]
    chexbert_classes: list[str]
    chexbert_conditions: dict[str, str | None]
    count_condition: CountCondition


# ---------------------------------------------------------------------------------------------
# regular expressions built from the word lists
# ---------------------------------------------------------------------------------------------

def _alt(phrases: Iterable[str]) -> str:
    """Alternatives for whole phrases, longest first. "..." stands for up to three words."""
    def one(p: str) -> str:
        out = ""
        for i, w in enumerate(p.lower().split()):
            if w == "...":
                out += r"(?:,?[\s-]+[\w']+){0,3}?"
            else:
                out += (r"[\s-]+" if i else "") + re.escape(w)
        return out
    return "|".join(one(p) for p in sorted(set(phrases), key=len, reverse=True))


def _phrase(phrases: Iterable[str], after: str = "") -> re.Pattern:
    return re.compile(rf"(?<![a-z0-9])(?:{_alt(phrases)})(?![a-z0-9]){after}")


def _blank(text: str, *patterns: re.Pattern) -> str:
    """Replace every match by "~" (same length), so that positions stay valid."""
    for p in patterns:
        text = p.sub(lambda m: "~" * len(m.group()), text)
    return text


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    findings: tuple[str, ...]


class _Rules:
    """All compiled patterns for one lexicon."""

    def __init__(self, lex: Lexicon):
        self.lex, w = lex, lex.wording
        fill = rf"(?:(?:{_alt(w.fillers)})[\s-]+)*"
        joined = r"(?:(?:\s*,\s*|\s+)(?:and|or|nor)?\s*)"
        change = rf"(?:{_alt(w.change)})"
        heart_change = rf"(?:{_alt(set(w.change) - set(w.enlarge))})"
        neg = r"(?<![a-z])(?:no|not|without|never|nor)[\s-]+"
        still = rf"(?<![a-z])(?:{_alt(w.still_present)})[\s-]+{fill}(?:{_alt(w.resolved)})(?![a-z])"
        earlier = rf"(?<![a-z])not[\s-]+(?:(?:{_alt(w.earlier)})[\s-]+(?:{_alt(w.seen)})|" \
                  rf"(?:{_alt(w.seen)})[\s-]+(?:{_alt(w.earlier)}))(?![a-z])"
        doubt = rf"(?<![a-z])(?:{_alt(w.uncertain_before)})[\s-]+{fill}(?:{_alt(w.doubt_about_other)})(?![a-z])"
        not_new = rf"(?!{joined}{fill}(?:{_alt(w.new)})(?![a-z]))"

        def unchanged(words: str) -> re.Pattern:
            return re.compile(rf"{neg}{fill}{words}(?:{joined}{fill}{words})*(?![a-z]){not_new}")

        # phrases with a negation that says nothing against the finding (D13)
        self.neutral = (unchanged(change), re.compile(still), re.compile(earlier))
        self.neutral_heart = (unchanged(heart_change), re.compile(still), re.compile(earlier))
        self.other_doubt = re.compile(doubt)

        self.not_findings = _phrase(lex.not_findings)
        self.terms = {f: _phrase(t) for f, t in lex.finding_terms.items()}
        self.any_term = _phrase([t for ts in lex.finding_terms.values() for t in ts])
        h = lex.heart
        self.heart_size, self.heart_plain = _phrase(h.size_subjects), _phrase(h.plain_subjects)
        self.heart_heading = re.compile(rf"^\W*(?:{_alt(h.headings)})\s*:")
        self.heart_not = _phrase(h.not_subjects)
        self.heart_word = _phrase([*h.size_subjects, *h.plain_subjects])
        self.heart_judge = [("POS", _phrase(h.enlarged)), ("NEG", _phrase(h.normal)), ("UNC", _phrase(h.unclear))]
        self.heart_no_change = _phrase([*h.no_change])
        self.now = re.compile(rf"(?<![a-z])(?:{_alt(w.now)})\s+(?:[a-z]+\s+){{0,3}}?$")

        self.heart_followers = _phrase(h.followers)
        self.other_topic = _phrase(h.other_topic)

        self.negator = _phrase(w.negation_before)
        self.not_directly = re.compile(rf"(?<![a-z])not[\s-]+{fill}$")          # "not enlarged"
        self.resolved_before = _phrase(w.resolved_before)
        self.negation_after = re.compile(
            rf"(?<![a-z])(?:(?:not|no longer)[\s-]+{fill}(?:{_alt(w.seen)})|{_alt(w.negation_after)})(?![a-z])"
            rf"|(?<![a-z])(?:{_alt(w.short_verbs)}) not\W*$"
            rf"|:\s*(?:no|negative)(?:[\s-]+(?:evidence|{_alt(w.fillers)}))*\W*$")
        self.none = _phrase(w.none)
        self.fillers = _phrase(w.fillers)
        self.not_excluded_after = _phrase(w.not_excluded_after)
        self.not_excluded_before = _phrase(w.not_excluded_before)
        self.requests = _phrase(w.requests)
        # a request about a finding that is already known (G2, H3)
        self.follow_up = re.compile(
            rf"(?<![a-z])(?:(?:{_alt(w.follow_up)})(?!\s+for(?![a-z]))|(?:{_alt(w.follow_up_requests)})\s+"
            rf"(?:(?:the|{_alt(w.fillers)})\s+)*(?:{_alt(w.follow_up_change)}))(?![a-z])")
        self.seen = _phrase(w.seen)
        self.follow_up_if_known, self.known_word = _phrase(w.follow_up_if_known), _phrase(w.known_words)
        self.follow_up_not = _phrase(w.follow_up_not)
        self.uncertain_before = re.compile(rf"{_phrase(w.uncertain_before).pattern}|(?:^|\s)\?")
        self.uncertain_after = _phrase(w.uncertain_after, rf"(?=\W*$|\s*[,.;)]|\s+(?:{_alt(w.followers)})(?![a-z]))")

        self.if_any = re.compile(rf"(?<![a-z])(?:{_alt(w.if_any)})[\s,-]+(?:[a-z-]+\s+){{0,2}}$")

        # "worse on the right" (G6): the comparison ends where the location starts
        self.compared = re.compile(
            rf"(?<![a-z])(?:{_alt(w.compared)})"
            rf"(?:\s+(?!(?:{_alt([*w.not_compared, *w.place])})(?![a-z]))[a-z-]+){{0,2}}"
            rf"\s+(?:(?:{_alt(w.place)})\s+)?(?:the\s+)?$")
        self.widespread = re.compile(rf"(?<![a-z])(?:{_alt(w.widespread)})(?:,?\s+[a-z-]+){{0,3}}\s*$")
        self.no_change = re.compile(rf"\W*{fill}(?:{_alt(w.no_change)})(?:\s+(?:{_alt(w.no_change_followers)})"
                                    rf"(?![a-z])[^,;:]*)?\W*")

        self.contrast = _phrase(w.contrast)
        self.place = re.compile(rf"\W*(?:{_alt(w.place)})(?![a-z])")
        self.place_word = _phrase(w.place)
        self.verb = _phrase(w.verbs)
        self.plural = _phrase(w.plural_verbs)
        self.no_subject = re.compile(rf"\s*(?:a\s+)?(?:small\s+)?(?:{_alt([*w.no_subject, *w.verbs])})(?![a-z])")
        self.restart = re.compile(rf"\s*(?:{_alt(w.restart)})(?![a-z])")
        self.seen_end = re.compile(rf"(?:{_alt(w.seen)})\W*$")

        self.linking = _phrase(w.linking)
        self.behind_finding = re.compile(rf"\s+(?:{_alt(w.place_of_finding)})\s+(?:the\s+)?")
        self.breaker = re.compile(rf"(?<![a-z])(?:{_alt(lex.phrase_breakers)})(?![a-z])|[,;:()/~]")
        self.locations = _Locations(lex)

        # versus or "or" directly behind a finding (a location may stand in between): it is one of two options (F4)
        place = rf"(?:[\s-]+{self.locations.word}(?![a-z]))*"
        self.versus = re.compile(rf"^{place}(?:\s+[a-z]+)?\s+(?:{_alt(w.versus)})\.?\s+"
                                 rf"(?!(?:the\s+)?(?:{_alt(w.prior)}))")
        self.other_option = re.compile(rf"^{place}\s+(?:and/)?or\s+(?!{self.locations.word}(?![a-z]))([^,;:.]*)")

        # headings (A14, F5)
        hd = lex.headers
        side = _alt(hd.side_headings)
        words = rf"(?:{_alt([*hd.finding_heading_words, *(t for ts in lex.finding_terms.values() for t in ts)])})"
        self.sub_heading = re.compile(rf"^\W*(?:{_alt(hd.sub_headings)}|{side})\s*:")
        self.side_heading = re.compile(rf"^\W*({side})\s*:")
        self.finding_heading = re.compile(rf"^\W*({words}(?:(?:\s*[/,&]\s*|\s+){words})*)\s*:")

        # parts without their own finding word (F1), and parts about something else (F3)
        e = lex.ellipsis
        says = [*e.statement, *w.verbs, *w.seen, *w.none, *e.one, "no", "not"]
        self.says = _phrase(says)
        known = [*says, *e.glue, *w.place, *lex.location_links, *self.locations.kind]
        self.known = {x for p in known for x in p.split()}
        self.one = _phrase(e.one)
        self.describing = re.compile(rf"\W*(?:(?:and|the)\s+)*(?:{_alt(e.describing)})(?![a-z])")
        self.insert_at = _phrase([*w.verbs, *w.short_verbs, *w.seen, *w.negation_after, *w.place, "not", "no longer"])
        self.not_subject = re.compile(rf"[\s-]*(?:[a-z]+[\s-]+)?(?:{_alt(e.not_subjects)})(?![a-z])")
        self.other_subject = _phrase(e.other_subjects)
        self.normal = _phrase(lex.normal_words, r"(?!\s+of(?![a-z]))")
        self.states_it = _phrase([*e.statement, *w.seen, *w.none, *w.negation_after, *w.change,
                                  "no", "not", "negative"])
        self.place_words = {x for p in [*self.locations.kind, *lex.location_links] for x in p.split()}
        self.placed = re.compile(rf"(?<![a-z])(?:{_alt(w.place)})\s+(?:the\s+)?$")
        self.noun = re.compile(rf"(?:[\s-]+(?:sided|{_alt(lex.location_links)})(?![a-z]))*")

    def runs(self, text: str) -> list[list[Span]]:
        """Finding words of a lower-case text, without the heart; words that stand together are one run."""
        spans = [s for s in PatternBackend(self).spans(text) if set(s.findings) - {self.lex.heart.finding}]
        return _compounds(spans, text, self)

    def separators(self, pattern: re.Pattern, text: str, begin: int = 0, end: int | None = None) -> list[re.Match]:
        """Matches of ``pattern`` that separate two parts. Those inside a joined location are left out (G1)."""
        out: list[re.Match] = []
        for m in pattern.finditer(text, begin, len(text) if end is None else end):
            if not self._in_location(text, out[-1].end() if out else 0, *m.span()):
                out.append(m)
        return out

    def _in_location(self, text: str, start: int, a: int, b: int) -> bool:
        """Is the separator text[a:b] inside one location, as in "right upper, mid and lower lung"? Only link words may
        stand between the two places, and no new statement may start behind the separator. The part in front of it
        starts at ``start``."""
        token = self.locations.token
        front, behind = list(token.finditer(text, start, a)), token.search(text, b)
        if not front or not behind or not self.locations.link.fullmatch(text[front[-1].end():behind.start()]):
            return False
        nxt = _PART.search(text, behind.end())
        left, part = text[start:a], text[b: nxt.start() if nxt else len(text)]
        if not self.any_term.search(left) and not self.none.search(left):
            # one subject: "the right and left lung bases are clear", but not "right lower lobe, left lung clear"
            both = "and" in text[a:b] and (self.plural.search(part) or left[front[0].start() - start:].strip() in SIDES)
            if both or not self.any_term.search(text[:a]):
                return True
        if self.normal.search(part) or self.other_subject.search(part):
            return False                                # "and left lung is clear"
        # "effusion on the right, left base likely atelectasis": a new side and a finding of its own (H2)
        if text[a:b].strip() == "," and self._kind(behind) != "level" and (term := self.any_term.search(text, b)) \
                and self.links(text[behind.end():term.start()]):
            return False
        if self._own_verb(left) and self._own_verb(part):
            return False                                # "has decreased on the right and the left has increased"
        if term := self.any_term.search(part):          # "effusion on the right and left basilar atelectasis"
            gap = part[behind.end() - b:term.start()]
            if not any(p.search(gap) for p in (self.breaker, self.verb, self.linking, self.uncertain_before)):
                return False
        # "effusion on the right, left unchanged"
        levels = any(self._kind(m) != "side" for m in token.finditer(part))
        more = any(x not in self.place_words for x in re.findall(r"[a-z']+", part))
        return "and" in text[a:b] or levels or not more

    def links(self, gap: str) -> bool:
        """Does ``gap`` link a place to the finding behind it: "(left base) likely representing (atelectasis)" (H2)? Not
        inside a list of places: "(right) middle and left lower lobes likely representing (atelectasis)"."""
        return bool(self.linking.search(gap) or self.uncertain_before.search(gap)) \
            and not re.search(r"[,;:]|(?<![a-z])(?:and|or)(?![a-z])", gap)

    def _kind(self, token: re.Match) -> str:
        return self.locations.kind[re.sub(r"[\s-]+", " ", token.group())][0]

    def _own_verb(self, text: str) -> bool:
        """Is there a verb that does not belong to a part with "which" or "that"?"""
        m = self.verb.search(text)
        return bool(m) and not re.search(r"(?<![a-z])(?:which|that)(?![a-z])", text[: m.start()])

    def known_finding(self, text: str, start: int) -> int:
        """End of a request in front of ``start`` that is about a known finding: "to further evaluate the nodule" (G2),
        "to evaluate the nodule", but not "to evaluate the lungs and nodule" (H3). 0 if there is none."""
        ends = [m.end() for m in self.follow_up.finditer(text, 0, start)]
        for m in self.follow_up_if_known.finditer(text, 0, start):
            term = self.any_term.search(text, m.end())
            before = self.seen.sub("", text[m.end():term.start() if term else start])
            the = [k.end() for k in self.known_word.finditer(before)]
            if the and not self.breaker.search(before[the[-1]:]) and not self.verb.search(before[the[-1]:]):
                ends.append(m.end())
        return max(ends) if ends and not self.follow_up_not.search(text[max(ends):start]) else 0

    def spreads(self, finding: str, front: str, between: str) -> bool:
        """Does ``finding`` keep all its zones although a place follows? Only if the place is a comparison (G6): "edema,
        worse on the right". With a verb only for some findings (H1). ``front`` is the text before the finding,
        ``between`` the text from the finding to the place."""
        w, m = self.lex.wording, self.compared.search(between)
        if m is None or finding in w.compared_never:
            return False
        return finding in w.compared_always or not self.verb.search(between[: m.start()]) \
            or bool(self.widespread.search(front))

    def unchanged_heading(self, text: str) -> bool:
        """A finding heading and only "no change" words: "PNEUMOTHORAX: Stable." (G7)."""
        m = self.finding_heading.match(text)
        rest = text[m.end():] if m else ""
        return self.is_finding_heading(text) and bool(self.no_change.fullmatch(rest)) \
            and not self.locations.token.search(rest) and not self.any_term.search(rest)

    def is_finding_heading(self, text: str) -> bool:
        m = self.finding_heading.match(text)
        return bool(m and self.any_term.search(m.group(1)))

    def drop_heading(self, text: str) -> str:
        """Blank a finding name used as a heading, unless the text behind it speaks about that finding (F5)."""
        m = self.finding_heading.match(text)
        if not self.is_finding_heading(text):
            return text
        rest = _blank(text[m.end():], *self.locations.no_zone)
        no = re.match(r"\s*no(?![a-z])", rest)
        says = self.states_it.search(rest) or self.locations.token.search(self.blank_asides(rest))
        if self.any_term.search(rest) or not says or \
                no and not self.negation_after.match(":" + rest) and not self.neutral[0].match(rest.lstrip()):
            return "~" * m.end() + text[m.end():]
        return text

    def blank_asides(self, text: str) -> str:
        """Blank the locations in parts about something else: "right lung clear", "left hemidiaphragm is raised"."""
        edges = [0, *(x for m in self.separators(_PART, text) for x in m.span()), len(text)]
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if self._aside(text[a:b], bool(self.any_term.search(text[:a]))):
                text = text[:a] + self.locations.token.sub(lambda m: "~" * len(m.group()), text[a:b]) + text[b:]
        return text

    def _aside(self, part: str, after_finding: bool) -> bool:
        loc = self.locations.token.search(part)
        if loc is None or self.any_term.search(part):
            return False
        if self.normal.search(part) or self.heart_word.search(part) or self.heart_not.search(part):
            return True
        # in front of a finding it can be the reason for it: "left angle is blunted, which may be an effusion"
        if not after_finding or self.describing.match(part) or self.placed.search(part[: loc.start()]):
            return False
        rest = part[loc.end():]
        noun = self.noun.match(rest).end()
        if self.locations.whole_side.search(rest[:noun]) and re.match(r"\s+[a-z]", rest[noun:]):
            return not self.describing.match(rest[noun:])                 # "left lung hyperinflated"
        says = self.verb.search(rest) or re.search(r"(?<![a-z])not(?![a-z])", rest)     # "left not assessed"
        return bool(says) and any(x not in self.known for x in re.findall(r"[a-z']+", rest))


class _Locations:
    """Finds side and level words and groups them into locations."""

    def __init__(self, lex: Lexicon):
        self.kind: dict[str, tuple[str, tuple[str, ...]]] = {}
        for name, group, kind in [(k, v, "side") for k, v in lex.side_words.items()] + \
                                 [(k, v, "level") for k, v in lex.level_words.items()]:
            self.kind |= {" ".join(w.split()): (kind, (name,)) for w in group}
        self.kind |= {w: ("pair", tuple(v)) for w, v in lex.side_level_words.items()}
        self.kind |= {w: ("retro", ()) for w in lex.retrocardiac.words}
        self.token = _phrase(self.kind)
        side = rf"(?:{_alt([*lex.side_words['right'], *lex.side_words['left']])})"
        self.compare = re.compile(rf"(?<![a-z]){side}(?![a-z])[^,.;]{{0,40}}?(?:\bthan\b|>|<)\s*(?:on |in |at )?"
                                  rf"(?:the )?{side}(?![a-z])|(?<![a-z])(?:r\s*[<>]\s*l|l\s*[<>]\s*r)(?![a-z])")
        self.link = re.compile(rf"(?:[\s,/&-]|(?<![a-z])(?:{_alt(lex.location_links)})(?![a-z]))*")
        # "a moderate right and a small left effusion": size words may stand between two places
        part = _alt(set(lex.location_links) - set(lex.whole_side_nouns))
        self.sized = re.compile(rf"(?:[\s,/&-]|(?<![a-z])(?:{part})(?![a-z]))*"
                                rf"(?:(?<![a-z])(?:and|or)|,)\s+(?:(?:{_alt(lex.wording.restart)})\s+)+")
        self.joined = re.compile(r"(?<![a-z])(?:and|n?or|to|as well as)(?![a-z])|[,/&]")
        self.whole_side = _phrase(lex.whole_side_nouns)
        self.word = word = rf"(?:{_alt([*self.kind, *lex.location_links])})"
        loc = rf"(?:{_alt(self.kind)})"
        stop = _alt([*self.kind, "and", "or", "nor", "with", "without", "in", "at", "of", "on", "is", "are"])
        plain = rf"(?!(?:{stop})(?![a-z]))"
        noun = rf"(?:{_alt(lex.no_zone_nouns)})(?![a-z])"
        links = rf"(?!(?:and|n?or|to|of|in|at|on|the)(?![a-z])){word}"
        self.no_zone = (
            _phrase(lex.no_zone_phrases),
            re.compile(rf"(?<![a-z]){loc}(?:[\s-]+{links})*(?:[\s-]+{plain}[a-z']+){{0,2}}?[\s-]+{noun}"),
            re.compile(rf"(?<![a-z]){noun}(?:\s+[a-z]+){{0,3}}?\s+(?:in|on|at|from|via|over)\s+(?:the\s+)?{loc}"
                       rf"(?:[\s-]+{links})*(?![a-z])"),
            # "in the right lung, not in the left": the second place does not hold the finding
            re.compile(rf"(?<![a-z])not\s+(?:(?:{_alt(lex.wording.place)})\s+)?(?:the\s+)?{loc}(?:[\s-]+{links})*(?![a-z])"),
        )

    def find(self, text: str, stops: Sequence[int] = ()) -> list[_Location]:
        """Locations in a lower-case clause; words that set no zone must be blanked before. A location never goes over
        one of the positions in ``stops``."""
        text = self.compare.sub(lambda m: "both".ljust(len(m.group())), text)
        tokens = [(m.start(), m.end(), *self.kind[re.sub(r"[\s-]+", " ", m.group())])
                  for m in self.token.finditer(text)]
        out: list[_Location] = []
        run: list[tuple] = []
        for t in tokens:
            gap = text[run[-1][1]:t[0]] if run else ""
            linked = self.link.fullmatch(gap) and not any(run and run[-1][1] <= s < t[0] for s in stops)
            if run and not (linked or self.sized.fullmatch(gap)):
                out.append(self._location(run, text))
                run = []
            run.append(t)
        if run:
            out.append(self._location(run, text))
        return out

    def _location(self, run: list[tuple], text: str) -> _Location:
        groups: list[_Group] = []
        cur: _Group | None = None
        for i, (start, end, kind, value) in enumerate(run):
            gap = text[run[i - 1][1]:start] if i else ""
            joined, whole = bool(self.joined.search(gap)), bool(self.whole_side.search(gap))
            if not (cur and cur.accepts(kind, value, joined, whole)):
                cur = _Group(start=start)
                groups.append(cur)
            cur.add(kind, value)
            cur.end = end
        return _Location(run[0][0], run[-1][1], groups)


@dataclass
class _Group:
    """One side-and-level combination, for example "right middle and lower lobe"."""

    sides: set[str] = field(default_factory=set)
    levels: set[str] = field(default_factory=set)
    retro: bool = False
    closed: bool = False
    start: int = 0
    end: int = 0

    def accepts(self, kind: str, value: tuple[str, ...], joined: bool, whole: bool) -> bool:
        if self.closed or kind in ("pair", "retro") and not (kind == "retro" and self.sides and not self.levels):
            return False
        if kind == "retro":
            return not joined
        if kind == "side":
            if self.levels and self.sides:
                return False
            if self.levels or self.retro:                    # "lower lobes bilaterally", "apex of the left lung"
                return not self.sides and (not joined or value == ("both",))
            return not joined or not whole                   # "right and left lower lobes"
        return not self.retro and not (self.sides and not self.levels and joined and whole)

    def add(self, kind: str, value: tuple[str, ...]) -> None:
        if kind == "retro":
            self.retro = True
        elif kind == "level":
            self.levels.add(value[0])
        else:
            level_first = bool(self.levels) or self.retro
            self.sides |= BOTH if value[0] == "both" else {value[0]}
            if kind == "pair":
                self.levels.add(value[1])
            self.closed = kind == "pair" or level_first


@dataclass(frozen=True)
class _Location:
    start: int
    end: int
    groups: list[_Group]


# ---------------------------------------------------------------------------------------------
# module state: settings, rules, backend, cache
# ---------------------------------------------------------------------------------------------

@dataclass
class _State:
    settings: N1Settings
    lex: Lexicon
    rules: _Rules
    backend: object | None = None
    cache: OrderedDict = field(default_factory=OrderedDict)


_state: _State | None = None


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def valid_pairs() -> dict[str, list[str]]:
    """Finding -> its valid zones."""
    return _get().lex.valid_pairs


def configure(path: str | Path | None = None) -> N1Settings:
    """Load the ``settings`` block of a run config (default: the real-run config) and clear the cache."""
    global _state
    settings = load_config(resolve(path or DEFAULT_CONFIG), _RunConfig).settings
    lex = Lexicon.model_validate(yaml.safe_load(resolve(settings.zones_file).read_text(encoding="ascii")))
    _state = _State(settings, lex, _Rules(lex))
    return settings


def _get() -> _State:
    if _state is None:
        configure()
    return _state


def backend():
    """The configured backend. Raises if it cannot be used; never replaced by another one."""
    st = _get()
    if st.backend is None:
        if st.settings.backend == "patterns":
            st.backend = PatternBackend(st.rules)
        elif st.settings.backend == "double":
            st.backend = DoubleBackend()
        else:
            if st.settings.chexbert is None:
                raise ValueError("backend chexbert needs a chexbert block in the settings")
            st.backend = ChexbertBackend(st.settings.chexbert, st.lex)
    return st.backend


def findings() -> list[str]:
    """The findings of the finding list, in config order."""
    return list(_get().lex.valid_pairs)


def clear_cache() -> None:
    _get().cache.clear()


def cache_len() -> int:
    return len(_get().cache)


# ---------------------------------------------------------------------------------------------
# reading and sections
# ---------------------------------------------------------------------------------------------

_HEADER = re.compile(r"[ \t]*([A-Za-z][A-Za-z0-9 ()/,.&_'#-]*?)[ \t]*:(?=\s|$)(.*)", re.S)
_ITEM = re.compile(r"\s*(?:\(?\d{1,2}[.)]|[-*])\s+(?=\S)")


@dataclass(frozen=True)
class Parsed:
    """Text to read (paragraphs separated by newlines) and what the layout looked like. No text is logged."""

    text: str
    section_type: str
    not_read: tuple[str, ...]
    unlisted: int


@dataclass
class _Section:
    kind: str                          # findings | impression | excluded | not_read | sub | unlisted | start
    name: str
    lines: list[str] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        return bool(re.search(r"[A-Za-z]", " ".join(self.lines)))


def read_report(path: str | Path) -> str:
    """Raw report text. Bytes that are not UTF-8 are replaced."""
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _header(line: str, rules: _Rules) -> tuple[str, str, str] | None:
    """(kind, name, rest of the line) if the line starts with a section header."""
    h = rules.lex.headers
    m = _HEADER.fullmatch(line)
    if m:
        name, rest = " ".join(m.group(1).split()), m.group(2)
    else:                              # a main header may stand alone on its line without a colon
        name, rest = " ".join(line.split()), ""
        if name != name.upper() or name.lower() not in {*h.findings, *h.impression}:
            return None
    low = name.lower()
    for kind in ("findings", "impression", "not_read", "excluded"):
        if low in getattr(h, kind):
            return kind, low, rest
    if name != name.upper():           # "Lungs: clear" inside a sentence is text, not a header
        return None
    if low in h.sub_headings or rules.is_finding_heading(f"{low}:") or low in h.side_headings:
        return "sub", low, rest
    for kind, words in (("main", h.main_words), ("not_read", h.not_read_words), ("excluded", h.excluded_words),
                        ("exam_title", h.exam_title_words)):
        for w in words:
            if w in low:
                return (w if kind == "main" else kind), (w if kind == "not_read" else low), rest
    return "unlisted", low, rest


def _split_sections(raw: str, rules: _Rules) -> list[_Section]:
    h, main = rules.lex.headers, ("findings", "impression", "exam_title")
    raw = raw.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    out = [_Section("start", "")]
    last_main: str | None = None       # the section that an unlisted heading interrupted
    for line in raw.split("\n"):
        if " ".join(line.split()).lower().rstrip(":") in h.ignored_lines:
            continue
        head = _header(line, rules)
        cur = out[-1]
        if head is None:
            cur.lines.append(line)
            continue
        kind, name, rest = head
        if kind == "sub" and cur.kind in main:
            cur.lines += ["", line]    # the heading starts a new paragraph and stays with its text
        elif kind == "sub" and cur.kind == "unlisted" and last_main:
            out.append(_Section(last_main, name, [line]))
        else:
            last_main = kind if kind in main else last_main if kind == "unlisted" else None
            out.append(_Section(kind, name, [line if kind == "sub" else rest]))
    return [s for s in out if s.kind not in main or s.has_text]       # a main header without text is absent (F6)


def _drop_first_paragraph(lines: list[str]) -> list[str]:
    """Text after the first blank line that follows some text (D16, A11)."""
    seen = False
    for i, line in enumerate(lines):
        if line.strip():
            seen = True
        elif seen:
            return lines[i + 1:]
    return []


def _join(lines: Iterable[str], rules: _Rules) -> str:
    """Join wrapped lines. Blank lines and list items start a new paragraph."""
    paragraphs: list[str] = []
    new = True
    for line in lines:
        text = " ".join(line.split())
        if not text:
            new = True
            continue
        last = paragraphs[-1] if paragraphs else ""
        bare = re.fullmatch(r"[^a-z]*:", last) and (
            rules.sub_heading.match(last.lower()) or rules.is_finding_heading(last.lower()))
        if (new or _ITEM.match(line)) and not bare:
            paragraphs.append(_ITEM.sub("", line).strip() if _ITEM.match(line) else text)
            paragraphs[-1] = " ".join(paragraphs[-1].split())
        else:
            paragraphs[-1] += " " + text
        new = False
    return "\n".join(paragraphs)


def parse_sections(raw: str) -> Parsed:
    """Find the text to read: FINDINGS and IMPRESSION, or the whole report without excluded sections."""
    st = _get()
    parts = _split_sections(raw, st.rules)
    not_read = tuple(sorted({s.name for s in parts if s.kind == "not_read"}))
    unlisted = sum(s.kind == "unlisted" for s in parts)
    kinds = {"findings" if s.kind == "exam_title" else s.kind for s in parts} & {"findings", "impression"}
    if kinds:
        text = "\n".join(t for s in parts if s.kind in ("findings", "impression", "exam_title")
                         if (t := _join(s.lines, st.rules)))
        return Parsed(text, " and ".join(sorted(kinds)), not_read, unlisted)
    texts = [_join(_drop_first_paragraph(s.lines) if s.kind in ("excluded", "not_read") else s.lines, st.rules)
             for s in parts]
    return Parsed("\n".join(t for t in texts if t), "whole report", not_read, unlisted)


def sections(raw: str) -> str:
    """Text to read from a raw report; wrapped lines are joined, paragraphs are separated by newlines."""
    return parse_sections(raw).text


def sentences(text: str) -> list[str]:
    """Sentences of the output of :func:`sections`, in order. The position is the sentence id."""
    lex = _get().lex
    never, soft = set(lex.abbreviations), set(lex.abbreviations_soft)
    out: list[str] = []
    for paragraph in text.split("\n"):
        start = 0
        for m in re.finditer(r"[.!?]+[\"')\]]*\s+", paragraph):
            word = re.search(r"([A-Za-z](?:[A-Za-z.]*[A-Za-z])?)$", paragraph[start:m.start()])
            last = word.group(1).lower() if word else ""
            nxt = paragraph[m.end():m.end() + 1]
            alone = not re.search(r"[A-Za-z_]", paragraph[start:m.start()])      # "1." or "?" at the start
            if alone or last in never or (last in soft and not nxt.isupper()):
                continue
            out.append(paragraph[start:m.end()].strip())
            start = m.end()
        out.append(paragraph[start:].strip())
    return [s for s in out if s]


# ---------------------------------------------------------------------------------------------
# clauses
# ---------------------------------------------------------------------------------------------

_SEP = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+")
_SEP_WITH = re.compile(r"\s*,\s*(?:(?:and|with)\s+)?|\s+(?:and|with)\s+")
_OR = re.compile(r"(?<![a-z])n?or(?![a-z])")
_PART = re.compile(r"[,;:]|(?<![a-z])(?:and|with|without|while|but|though|although|however)(?![a-z])")
_ADDED = re.compile(r"(?<![a-z])(?:with|without|causing|due|from|by)(?![a-z])")


class _Splitter:
    """Cuts a sentence where a new statement starts, so that one clause holds one statement per finding."""

    def __init__(self, rules: _Rules):
        self.r = rules

    def split(self, sentence: str) -> list[str]:
        text = _blank(sentence.lower(), *self.r.neutral)
        spans = [(0, len(text))]
        for rule in (self._hard, self._verbs, self._restart, self._parts):
            spans = [(a + i, a + j) for a, b in spans for i, j in self._apply(rule, text[a:b])]
        out: list[str] = []
        end = 0
        for a, b in spans:
            clause = self._trim(sentence[a:b])
            if not re.search(r"[A-Za-z0-9]", clause):
                continue
            if out and (n := self._own_part(text[a:b], out[-1].lower(), bool(self.r.contrast.search(text[end:a])))):
                out.append(self._fill(self._trim(sentence[a:a + n]), out[-1]))
                clause = self._trim(sentence[a + n:b])      # what follows is a statement of its own
            if re.search(r"[A-Za-z0-9]", clause):
                out.append(clause)
            end = b
        return out if len(out) > 1 else [sentence]

    def _parts(self, seg: str) -> list[tuple[int, int]]:
        """Cut in front of a part that speaks about the same finding elsewhere: ", none on the left" (F1)."""
        seps = self.r.separators(_SEP_WITH, seg)
        ends = [m.start() for m in seps[1:]] + [len(seg)]
        return [m.span() for m, end in zip(seps, ends, strict=False)
                if self._elliptical(seg[m.end():end], seg[: m.start()], False)]

    def _own_part(self, part: str, left: str, contrast: bool) -> int:
        """Length of the front of ``part`` that speaks about the finding of ``left``; 0 if there is none.
        In "none on the left, right lung clear" it ends at the comma."""
        if self._elliptical(part, left, contrast):
            return len(part)
        start = re.match(r"(?:[\s,;]|(?:and|or|with)\s+)*", part).end()
        ends = [m.start() for m in _SEP_WITH.finditer(part, start)] + [len(part)]
        if not self._elliptical(part[start:ends[0]], left, contrast):
            return 0
        n = ends[0]
        for end in ends[1:]:
            if not self._known(part[n:end]):
                break
            n = end
        return n

    def _elliptical(self, part: str, left: str, contrast: bool) -> bool:
        """Is ``part`` a statement of its own about the finding of ``left``, without naming it?"""
        r = self.r
        part = re.sub(r"^(?:[\s,;]|(?:and|or|with)\s+)+", "", part)
        if self._has_finding(part) or not r.runs(left) or r.locations.compare.search(part):
            return False
        near = _SEP_WITH.split(left)[-1]                # the part right before must not be about something else
        if not (self._has_finding(near) or self._known(near)):
            return False
        none = r.none.search(part)
        clean = _blank(part, *r.locations.no_zone)
        loc = r.locations.token.search(clean)
        if r.describing.match(part) and not contrast or not self._known(clean):
            return False
        if loc is None:                                 # ", none calcified": cut, but nothing is known about a side
            return False
        placed = r.place_word.search(clean, 0, loc.start())
        if not placed and not none and r.not_subject.match(clean[loc.start():]):
            return False                                # "left lung unchanged"
        if not (contrast or none or r.says.search(clean)):
            return False
        before = _blank(left, *r.locations.no_zone, r.sub_heading)
        return contrast or bool(r.locations.token.search(before)) or bool(none and r.says.search(before))

    def _known(self, text: str) -> bool:
        return all(w in self.r.known for w in re.findall(r"[a-z']+", text))

    def _fill(self, part: str, left: str) -> str:
        """Add the finding word: "none on the left" -> "no effusion on the left". In memory only."""
        r, low = self.r, part.lower()
        runs = r.runs(left.lower())
        head = runs[:1]
        for a, b in zip(runs, runs[1:], strict=False):  # "effusion with atelectasis": the effusion is meant
            if _ADDED.search(left.lower()[a[-1].end:b[0].start]):
                break
            head.append(b)
        names = [left[x[0].start:x[-1].end] for x in head]
        if none := r.none.search(low):
            rest = " ".join((part[: none.start()] + part[none.end():]).split())
            return f"no {' or '.join(names)} {rest}"
        name = " or ".join(names) if re.match(r"no(?![a-z])", low) else names[-1]
        if one := r.one.search(low):
            return part[: one.start()] + name + part[one.end():]
        if at := r.insert_at.search(low):
            i = at.start()
        else:
            loc = r.locations.token.search(low)
            i = loc.end() + re.match(rf"(?:[\s-]+{r.locations.word}(?![a-z]))*", low[loc.end():]).end()
        return " ".join(f"{part[:i]} {name} {part[i:]}".split()).replace(" .", ".").replace(" ,", ",")

    @staticmethod
    def _apply(rule, seg: str) -> list[tuple[int, int]]:
        cuts = sorted(rule(seg))                       # (end of the left part, start of the right part)
        edges = [0, *(x for c in cuts for x in c), len(seg)]
        return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]

    @staticmethod
    def _trim(clause: str) -> str:
        return re.sub(r"^(?:[\s,;]|(?:and|or|with)\s+)+|[\s,;]+$", "", clause, flags=re.I)

    def _has_finding(self, text: str) -> bool:
        return bool(self.r.any_term.search(text) or self.r.heart_word.search(text))

    def _continues(self, text: str) -> bool:
        """The part has no subject of its own ("but has resolved", "but a small one cannot be excluded")."""
        return bool(self.r.no_subject.match(text)) and not self._has_finding(text)

    def _only_place(self, text: str) -> bool:
        return bool(self.r.place.match(text)) and not self._has_finding(text) and not self.r.verb.search(text)

    def _hard(self, seg: str) -> list[tuple[int, int]]:
        cuts = [(m.start(), m.end()) for m in re.finditer(r";", seg)]
        for m in self.r.contrast.finditer(seg):
            nxt = re.search(r"[;]", seg[m.end():])
            part = seg[m.end():m.end() + nxt.start() if nxt else len(seg)]
            if not self._continues(part) or self._own_part(part, seg[: m.start()], True):
                cuts.append((m.start(), m.end()))
        for m in re.finditer(r"(?:(?:\s*,\s*|\s+)(?:and|with|but)\s+|\s*,\s*)"
                             r"(?=(?:no|neither|negative for|there)(?![a-z]))"
                             r"|\s+(?<!with or )(?=(?:without|w/o)(?![a-z]))", seg):
            cuts.append((m.start(), m.end()))
        keep: list[tuple[int, int]] = []
        for a, b in sorted(cuts):
            left = seg[keep[-1][1] if keep else 0: a]
            if keep and a < keep[-1][1] or self._only_place(left):
                continue
            keep.append((a, b))
        return keep

    def _verbs(self, seg: str) -> list[tuple[int, int]]:
        """Two parts that each have a finite verb and a subject are two clauses."""
        verbs = list(self.r.verb.finditer(seg))
        cuts: list[tuple[int, int]] = []
        for i, v in enumerate(verbs):
            before = verbs[i - 1].end() if i else 0
            seps = self.r.separators(_SEP, seg, before, v.start())
            seps = [m for m in seps if not self.r.no_subject.match(seg[m.end():v.end()])
                    or self._has_finding(seg[m.end():v.start()])]
            if not seps:
                continue
            if i == 0:                                 # "Small right effusion, left effusion has resolved"
                last = seps[-1]
                if ("and" in last.group() or self.r.plural.fullmatch(v.group())
                        or self.r.negator.search(seg[:v.start()]) or not self._has_finding(seg[:last.start()])
                        or not self._has_finding(seg[last.end():v.start()])):
                    continue
                cuts.append(last.span())
                continue
            strong = [m for m in seps if "," in m.group() and "and" in m.group()]
            pick = strong[-1] if strong else seps[0] if self.r.plural.fullmatch(v.group()) else seps[-1]
            cuts.append(pick.span())
        return cuts

    def _restart(self, seg: str) -> list[tuple[int, int]]:
        """After "no A, ..." or "possible A, ...": does the next item continue the list or start a new statement?"""
        neg, unc = self.r.negator.search(seg), self.r.uncertain_before.search(seg)
        cue = min((m for m in (neg, unc) if m), key=lambda m: m.start(), default=None)
        if cue is None:
            return []
        cuts: list[tuple[int, int]] = []
        left = cue.end()
        for m in self.r.separators(_SEP_WITH, seg, cue.end()):
            rest = seg[m.end():]
            if not self._has_finding(seg[left:m.start()]) or _OR.search(rest):
                continue
            if cue is not neg and "," not in m.group():
                continue
            nxt = _SEP_WITH.search(rest)
            item = rest[: nxt.start()] if nxt else rest
            term = self.r.any_term.search(item) or self.r.heart_word.search(item)
            if term is None:
                continue
            located = self.r.locations.token.search(item, 0, term.start())
            verb = self.r.verb.search(item) and not self.r.seen_end.search(item)
            if self.r.restart.match(item) or located or verb:
                cuts.append(m.span())
                break                                  # what follows is a statement of its own
        return cuts


def split_clauses(sentence: str) -> list[str]:
    """Clauses of a sentence. A sentence with one clause is returned unchanged."""
    return _Splitter(_get().rules).split(sentence)


# ---------------------------------------------------------------------------------------------
# backend: patterns
# ---------------------------------------------------------------------------------------------

class PatternBackend:
    """Own word rules in the style of NegBio (the NegBio package is not used)."""

    name, version, status = "patterns", "1", "rules TO VALIDATE"

    def __init__(self, rules: _Rules):
        self.r = rules

    def label(self, clauses: Sequence[str]) -> list[dict[str, str]]:
        return [self._clause(c) for c in clauses]

    def _clause(self, clause: str) -> dict[str, str]:
        low = re.sub(r"n't(?![a-z])", " not", clause.lower().replace("can't", "cannot"))
        low = self.r.drop_heading(_blank(low, self.r.not_findings))
        text = _blank(low, self.r.other_doubt, *self.r.neutral)
        spans = self.spans(text)
        if self.r.unchanged_heading(low):              # "no change" does not say whether there is one (G7)
            return {f: "UNC" for s in spans for f in s.findings}
        out: dict[str, str] = {}
        subjects = [m.span() for m in self.r.heart_word.finditer(text)]
        for s in spans:
            for f in s.findings:
                if f == self.r.lex.heart.finding and any(a < s.end and s.start < b for a, b in subjects):
                    continue                           # "enlarged heart": _heart decides
                out[f] = _best(out.get(f, "UNM"), self._state(text, s, spans))
        heart = self._heart(_blank(low, self.r.heart_not, self.r.other_doubt, *self.r.neutral_heart), spans)
        if heart != "UNM":
            f = self.r.lex.heart.finding
            out[f] = _best(out.get(f, "UNM"), heart)
        return out

    def spans(self, text: str) -> list[Span]:
        found: dict[tuple[int, int], list[str]] = {}
        for f, p in self.r.terms.items():
            for m in p.finditer(text):
                found.setdefault(m.span(), []).append(f)
        return [Span(a, b, tuple(fs)) for (a, b), fs in sorted(found.items())]

    def _before(self, pattern: re.Pattern, text: str, s: Span) -> re.Match | None:
        return next(iter(pattern.finditer(text, 0, s.start)), None)

    def _after(self, pattern: re.Pattern, text: str, s: Span, spans: list[Span]) -> re.Match | None:
        """A phrase behind the finding that speaks about it, not about a later finding."""
        m = pattern.search(text, s.end)
        if m is None:
            return None
        between = [x for x in spans if s.end <= x.start and x.end <= m.start()]
        if between:
            gap = text[s.end:between[-1].start]
            if self.r.verb.search(gap) or re.search(r"(?<![a-z])(?:with|without)(?![a-z])", gap):
                return None
            if "," in gap and not re.search(r"(?<![a-z])(?:and|n?or)(?![a-z])", gap):
                return None
        return m

    def _state(self, text: str, s: Span, spans: list[Span]) -> str:
        r = self.r
        if known := r.known_finding(text, s.start):    # the words of the request do not count (G2)
            text = "~" * known + text[known:]
        if self._after(r.not_excluded_after, text, s, spans) or self._before(r.not_excluded_before, text, s):
            return "UNC"
        if self._before(r.requests, text, s):
            return "UNC"
        doubt = self._before(r.uncertain_before, text, s)
        neg = self._before(r.negator, text, s) or self._resolved(text, s, spans)
        if neg and not self._negated_change(text[neg.end():s.start]):
            return "UNC" if doubt and doubt.start() < neg.start() else "NEG"
        if self._after(r.negation_after, text, s, spans) or r.not_directly.search(text[: s.start]):
            return "UNC" if doubt else "NEG"
        if none := self._none(text, s, spans):
            return none
        if text.rstrip().endswith("?"):
            return "UNC"
        if doubt or r.if_any.search(text[: s.start]) or self._after(r.uncertain_after, text, s, spans):
            return "UNC"
        if self._alternative(text, s, spans):
            return "UNC"
        return "POS"

    def _none(self, text: str, s: Span, spans: list[Span]) -> str | None:
        """"Pneumothorax: none" is NEG. In "small effusion, none ..." it is another part. "Nodules: none suspicious"
        does not say that there are no nodules, so it is UNC."""
        m = self.r.none.search(text, s.end)
        if m is None:
            return None
        gap = "".join(" " if any(x.start <= i < x.end for x in spans) else text[i] for i in range(s.end, m.start()))
        if not re.fullmatch(r"(?:[\s:,~-]|(?<![a-z])(?:and|n?or)(?![a-z]))*", gap):
            return None
        if gap.rstrip().endswith(",") and re.search(r"[a-z]", text[: spans[0].start]):
            return None
        what = re.match(r"\s+([a-z']+)", text[m.end():])
        return "NEG" if not what or what.group(1) in self.r.known or self.r.fillers.match(what.group(1)) else "UNC"

    def _resolved(self, text: str, s: Span, spans: list[Span]) -> re.Match | None:
        """"Resolved right effusion": only if no finding stands before the word."""
        m = self._before(self.r.resolved_before, text, s)
        return m if m and not any(x.end <= m.start() for x in spans) else None

    def _negated_change(self, between: str) -> bool:
        """"No consolidation or increase in the effusion": the change is negated, not the effusion."""
        w = self.r.lex.wording
        return bool(re.search(rf"(?<![a-z])(?:{_alt(w.change)})(?:\s+\w+){{0,2}}\s+(?:in|of)(?![a-z])[^,;]*$", between))

    def _alternative(self, text: str, s: Span, spans: list[Span]) -> bool:
        """"Atelectasis or consolidation", "atelectasis versus consolidation": neither is certain."""
        i = spans.index(s)
        behind = text[s.end:]
        for x in spans[i + 1:]:                        # only words between this finding and the next one count
            behind = behind[: x.start - s.end] + "#" + behind[x.start - s.end + 1:]
        if self.r.versus.search(behind):
            return True
        other = self.r.other_option.search(behind)
        if other and "#" not in other.group(1):
            return True
        for a, b in zip(spans[max(i - 1, 0): i + 1], spans[max(i, 1): i + 2], strict=False):
            gap = text[a.end:b.start]
            if a.findings != b.findings and re.fullmatch(
                    r"\W*(?:and/)?(?:\w+\W+)?(?:or|versus|vs)\W+(?:\w+\W+){0,4}", gap):
                return True
        return False

    def _heart(self, text: str, spans: list[Span]) -> str:
        """The heart needs a judgement about its size (D4)."""
        r = self.r
        heading = r.heart_heading.match(text)
        if heading:
            subject, needs_word = (heading.start(), heading.end()), True
        elif m := r.heart_size.search(text):
            subject, needs_word = m.span(), False
        elif m := r.heart_plain.search(text):
            subject, needs_word = m.span(), True
        else:
            return "UNM"
        found = self._judgement(text, subject)
        if found is None:
            return "UNC" if not needs_word or r.heart_no_change.search(text) or r.neutral[0].search(text) else "UNM"
        state, a, b = found
        s = Span(a, b, (r.lex.heart.finding,))
        around = self._state(text, s, sorted([*spans, s], key=lambda x: x.start))
        if state == "POS":
            return around
        if state == "NEG":
            return "NEG" if around == "POS" else "UNC"
        return "UNC"

    def _judgement(self, text: str, subject: tuple[int, int]) -> tuple[str, int, int] | None:
        """Nearest judgement: directly in front of the subject ("normal heart size"), otherwise behind it."""
        front = re.search(r"[^,;:]*$", text[: subject[0]]).group()
        offset = subject[0] - len(front)
        hits = [(offset + m.start(), offset + m.end(), state)
                for state, p in self.r.heart_judge for m in p.finditer(front)]
        hits = [h for h in hits if self._in_front(text[h[1]:subject[0]])]
        back = [(m.start(), m.end(), state) for state, p in self.r.heart_judge for m in p.finditer(text, subject[1])]
        back = [h for h in back if self._behind(text[subject[1]:h[0]], text[h[1]:])]
        if hits and not any(self.r.now.search(text[: h[0]]) for h in back):
            a, b, state = max(hits)
            return state, a, b
        if not back:
            return None
        a, b, state = next((h for h in sorted(back) if self.r.now.search(text[: h[0]])), min(back))
        return state, a, b


    def _in_front(self, gap: str) -> bool:
        """"Normal size of the heart", but not "large effusion obscures the heart" (F2)."""
        r = self.r
        plain = re.sub(r"(?<![a-z])of(?![a-z])", "  ", gap)
        return bool(re.fullmatch(r"(?:\s+[a-z']+){0,3}\s+", gap)) and not any(
            p.search(plain) for p in (r.breaker, r.any_term, r.verb, r.locations.token))

    def _behind(self, gap: str, after: str) -> bool:
        """"Heart is enlarged", but not "heart is stable, enlarged pulmonary arteries" (F2). ``gap`` is the text
        between the heart and the judgement, ``after`` the text behind the judgement."""
        r = self.r
        for m in r.other_topic.finditer(gap):           # "given the large effusion"
            if not r.verb.search(gap, m.end()):
                return False
        *first, last = _SEP_WITH.split(gap)
        said = any(r.verb.search(x) or r.heart_no_change.search(x) for x in first)
        words = re.findall(r"[a-z']+", last)
        if said and any(w not in r.known and not w.endswith("ly") for w in words):
            return False                                # "heart size stable, left atrium enlarged"
        if not re.match(r"\s*[a-z]", after) or r.heart_followers.match(after.lstrip()):
            return True
        return not first and bool(r.verb.search(gap)) and not re.search(r"(?<![a-z])(?:an?|the)(?![a-z])", gap)


def _best(a: str, b: str) -> str:
    return max(a, b, key=STATE_ORDER.index)


class DoubleBackend:
    """Test double: answers from ``answers`` (clause -> {finding: state}) and records what it was asked."""

    name, version, status = "double", "1", "test only"

    def __init__(self) -> None:
        self.answers: dict[str, dict[str, str]] = {}
        self.calls: list[str] = []

    def label(self, clauses: Sequence[str]) -> list[dict[str, str]]:
        self.calls += clauses
        return [dict(self.answers.get(c, {})) for c in clauses]


# ---------------------------------------------------------------------------------------------
# backend: CheXbert
# ---------------------------------------------------------------------------------------------

def pick_device(wanted: str, torch) -> str:
    """``auto`` takes the GPU if there is one. ``cuda`` without a GPU is an error, never a silent change."""
    gpu = torch.cuda.is_available()
    if wanted == "cuda" and not gpu:
        raise ValueError("device is cuda, but there is no GPU that torch can use")
    return "cuda" if gpu and wanted != "cpu" else "cpu"


class ChexbertBackend:
    """Runs CheXbert weights from local files. Own code, written from the public description of the model:
    a BERT encoder whose first output position goes into 14 linear heads (13 with four classes, the
    last one, "No Finding", with two). NOT VERIFIED until it agrees with CheXbert's own program."""

    name = "chexbert"

    def __init__(self, cfg: ChexbertSettings, lex: Lexicon):
        checkpoint, bert_dir = resolve(cfg.checkpoint), resolve(cfg.bert_dir)
        for p in (checkpoint, bert_dir):
            if not p.exists():
                raise FileNotFoundError(f"CheXbert file not found: {p}. "
                                        "Nothing is downloaded and no other backend is used.")
        import torch
        from transformers import BertConfig, BertModel, BertTokenizer

        self.cfg, self.lex, self.torch, self.status = cfg, lex, torch, cfg.status
        self.version = f"weights {cfg.sha256_converted or cfg.sha256_original or 'hash not recorded'}"
        self.tokenizer = BertTokenizer.from_pretrained(str(bert_dir), local_files_only=True)
        config = BertConfig.from_pretrained(str(bert_dir), local_files_only=True)
        n = len(lex.chexbert_conditions)
        sizes = [len(lex.chexbert_classes)] * (n - 1) + [2]
        self.model = torch.nn.ModuleDict({
            "bert": BertModel(config),
            "linear_heads": torch.nn.ModuleList([torch.nn.Linear(config.hidden_size, k) for k in sizes])})
        self.device = pick_device(cfg.device, torch)
        self._load(checkpoint)
        self.model.to(self.device).eval()

    def _load(self, checkpoint: Path) -> None:
        saved = self.torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        saved = {k.removeprefix("module."): v for k, v in saved.items()}
        wanted = set(self.model.state_dict())
        missing, extra = sorted(wanted - set(saved)), sorted(set(saved) - wanted)
        if missing or extra:
            raise ValueError(f"CheXbert weights do not fit: missing {missing[:5]} ({len(missing)}), "
                             f"unexpected {extra[:5]} ({len(extra)})")
        self.model.load_state_dict(saved, strict=True)

    def encode(self, text: str) -> list[int]:
        """Token ids: [CLS] text [SEP], cut to ``max_tokens`` as in CheXbert."""
        t = self.tokenizer
        ids = t.convert_tokens_to_ids(t.tokenize(" ".join(text.split())))
        return [t.cls_token_id, *ids[: self.cfg.max_tokens - 2], t.sep_token_id]

    def label(self, clauses: Sequence[str]) -> list[dict[str, str]]:
        """States per clause, in the order of ``clauses``. Clauses of similar length share a batch (less padding)."""
        torch, n = self.torch, self.cfg.batch_size
        ids = [self.encode(c) for c in clauses]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out: list[dict[str, str]] = [{} for _ in ids]
        for start in range(0, len(order), n):
            batch = order[start: start + n]
            pad = torch.nn.utils.rnn.pad_sequence([torch.tensor(ids[i]) for i in batch], batch_first=True,
                                                  padding_value=self.tokenizer.pad_token_id or 0).to(self.device)
            mask = torch.zeros_like(pad)
            for row, i in enumerate(batch):
                mask[row, : len(ids[i])] = 1
            with torch.no_grad():
                first = self.model["bert"](input_ids=pad, attention_mask=mask)[0][:, 0, :]
                classes = [head(first).argmax(dim=1).tolist() for head in self.model["linear_heads"]]
            for row, i in enumerate(batch):
                out[i] = self._states([c[row] for c in classes])
        return out

    def _states(self, classes: list[int]) -> dict[str, str]:
        out: dict[str, str] = {}
        for (condition, finding), c in zip(self.lex.chexbert_conditions.items(), classes, strict=True):
            state = self.lex.chexbert_classes[c]
            if finding and state != "UNM":
                out[finding] = state
            elif condition == self.lex.count_condition.name and state in ("POS", "UNC"):
                out[condition] = state                 # only counted, never a finding
        return out


# ---------------------------------------------------------------------------------------------
# labels with a cache
# ---------------------------------------------------------------------------------------------

def label_clauses(clauses: Sequence[str]) -> list[dict[str, str]]:
    """States per clause (findings that are not mentioned are left out). Each different clause is sent to the
    backend once; the most recent ones stay in memory (``cache_size``) and are never written to disk."""
    st = _get()
    known = {c: st.cache[c] for c in clauses if c in st.cache}
    todo = [c for c in dict.fromkeys(clauses) if c not in known]
    if todo:
        known.update(zip(todo, backend().label(todo), strict=True))
    for c in dict.fromkeys(clauses):
        st.cache[c] = known[c]
        st.cache.move_to_end(c)
    while len(st.cache) > st.settings.cache_size:
        st.cache.popitem(last=False)
    return [dict(known[c]) for c in clauses]


def label_sentence(sentence: str) -> dict[str, str]:
    """State of every finding in one sentence or clause: {finding: POS | NEG | UNC | UNM}."""
    out = dict.fromkeys(findings(), "UNM")
    for labels in label_clauses(split_clauses(sentence)):
        for f, s in labels.items():
            if f in out:
                out[f] = _best(out[f], s)
    return out


# ---------------------------------------------------------------------------------------------
# zones
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ZoneHit:
    """Zones of one finding in one clause: zone -> zone_inferred, and the rule that gave them:
    own | shared_forward | shared_backward | side_heading | unlocalised | compared | invalid_zone | no_word | heart.
    compared: all zones, because the only place is a comparison ("worse on the right", G6)."""

    zones: dict[str, bool]
    rule: str


def _all_zones(finding: str, lex: Lexicon, sides: Iterable[str] = BOTH) -> dict[str, bool]:
    allowed = {z for s in sides for z in SIDES[s]}
    return {z: True for z in lex.valid_pairs[finding] if z in allowed}


def _group_sides(groups: list[_Group]) -> set[str]:
    return {s for g in groups for s in g.sides}


def _own_zones(finding: str, groups: list[_Group], lex: Lexicon) -> dict[str, bool]:
    """Zones named for a finding. Only a side together with a level is explicit (D6); retrocardiac is not (D7)."""
    pairs = [g for g in groups if g.sides and g.levels]
    retro = [g for g in groups if g.retro]
    sides = [g for g in groups if g.sides and not g.levels and not g.retro]
    levels = [g for g in groups if g.levels and not g.sides]
    out: dict[str, bool] = {}
    if retro:
        named = _group_sides(retro) or _group_sides(sides) or {"left"}
        r = lex.retrocardiac
        out |= {(r.zone_if_right if s == "right" else r.zone): True for s in named}
        sides = [] if not _group_sides(retro) else sides
    elif sides and levels and not pairs:               # "left pneumothorax at the apex"
        pairs = [_Group(_group_sides(sides), {x for g in levels for x in g.levels})]
        sides = levels = []
    covered = _group_sides(pairs) | _group_sides(retro)
    for g in sides:
        if not g.sides <= covered:                     # "right lung, mostly the right lower lobe": keep the exact part
            out |= {z: True for z in _all_zones(finding, lex, g.sides)}
    for g in levels:
        out |= {lex.level_zones[x][s]: True for x in g.levels for s in BOTH if lex.level_zones[x][s] not in out}
    out |= {lex.level_zones[x][s]: False for g in pairs for x in g.levels for s in g.sides}
    return {z: inferred for z, inferred in out.items() if z in lex.valid_pairs[finding]}


def _compounds(spans: list[Span], text: str, rules: _Rules) -> list[list[Span]]:
    """Groups finding words that stand directly together, like "nodular opacity"."""
    out: list[list[Span]] = []
    for s in spans:
        if out and not rules.breaker.search(text[out[-1][-1].end:s.start]):
            out[-1].append(s)
        else:
            out.append([s])
    return out


def _attach(locations: list[_Location], runs: list[list[Span]], text: str, rules: _Rules) -> list[tuple[list, list]]:
    """For each run of finding words: the locations in front of it and those behind it."""
    own: list[tuple[list, list]] = [([], []) for _ in runs]
    waiting: list[tuple[int, _Location]] = []
    for loc in locations:
        nxt = next((i for i, r in enumerate(runs) if r[0].start >= loc.end), None)
        prev = next((i for i in reversed(range(len(runs))) if runs[i][-1].end <= loc.start), None)
        link = text[runs[prev][-1].end:loc.start] if prev is not None else ""
        if nxt is not None and rules.behind_finding.fullmatch(link) and any(
                x not in rules.place_words for x in re.findall(r"[a-z']+", text[loc.end:runs[nxt][0].start])):
            # "opacity at the right base likely representing atelectasis": the place belongs to the opacity (H2)
            own[prev][1].append(loc)
        elif nxt is not None and prev is not None and len(loc.groups) > 1 and rules.place_word.search(link) \
                and not rules.breaker.search(text[loc.end:runs[nxt][0].start]):
            # "effusion at both bases and right apical pneumothorax": the last place belongs to what follows
            *first, last = loc.groups
            own[prev][1].append(_Location(loc.start, first[-1].end, first))
            own[nxt][0].append(_Location(last.start, loc.end, [last]))
        elif nxt is not None and (not rules.breaker.search(text[loc.end:runs[nxt][0].start]) or (
                own[prev][1] if prev is not None else []) and text[own[prev][1][-1].end:loc.start].strip() == ","
                and rules.links(text[loc.end:runs[nxt][0].start])):
            own[nxt][0].append(loc)                    # also "effusion on the right, left base may be atelectasis" (H2)
        elif prev is not None and not (nxt is not None and re.fullmatch(
                r"\W*(?:and|or|with)\W+(?:\w+\W+)?", link)):
            own[prev][1].append(loc)
        elif nxt is not None:
            waiting.append((nxt, loc))
    for i, loc in waiting:                             # "in the right upper lobe, there is a nodule"
        if not (own[i][0] or own[i][1]):
            own[i][0].append(loc)
    return own


def assign_zone(clause: str, findings: Iterable[str], side: str | None = None) -> dict[str, ZoneHit]:
    """Zones for each given finding in one clause (D6, D7, D14, D15). ``side`` is the side of a RIGHT LUNG or
    LEFT LUNG heading above the clause; it counts where the clause names no side (F5)."""
    st = _get()
    lex, rules = st.lex, st.rules
    no_share = {lex.heart.finding, "pulmonary_oedema"}
    text = clause.lower()
    if m := rules.side_heading.match(text):
        side = lex.headers.side_headings[" ".join(m.group(1).split())]
    text = _blank(text, rules.sub_heading, *rules.locations.no_zone, rules.not_findings)
    text = rules.drop_heading(text)
    single = len(rules.locations.find(text)) == 1
    text = rules.blank_asides(text)
    # "effusion on the right and left basilar atelectasis" holds two locations (G1)
    locations = rules.locations.find(text, [m.start() for m in rules.separators(_PART, text)])
    wanted = list(findings)
    runs = rules.runs(text)
    own = _attach(locations, runs, text, rules)
    compared: dict[int, tuple[list[_Group], set[str]]] = {}
    for i, (front, behind) in enumerate(own):          # "edema, worse on the right" does not limit the edema (G6, H1)
        spread = {f for s in runs[i] for f in s.findings if behind and not front and rules.spreads(
            f, text[: runs[i][0].start], text[runs[i][-1].end:behind[0].start])}
        if spread:
            compared[i], own[i] = ([_with_side(g, side) for loc in behind for g in loc.groups], spread), ([], [])
    located = [[_with_side(g, side) for loc in (*a, *b) for g in loc.groups] for a, b in own]
    out: dict[str, ZoneHit] = {}
    for f in wanted:
        if f == lex.heart.finding:
            out[f] = ZoneHit(dict.fromkeys(lex.valid_pairs[f], False), "heart")
            continue
        mine = [i for i, run in enumerate(runs) if any(f in s.findings for s in run)]
        if not mine:                                   # A17: the backend sees a finding that has no word here
            one = [_with_side(g, side) for g in locations[0].groups] if single and locations else []
            verb = rules.verb.search(text)
            than = bool(one) and rules.spreads(f, text[: verb.start()] if verb else "", text[: locations[0].start])
            zones = _all_zones(f, lex, [side] if side else BOTH) if than or not one else _own_zones(f, one, lex)
            zones |= _named(f, one if than else [], lex)
            out[f] = ZoneHit(zones, "no_word" if zones else "invalid_zone")
            continue
        mine = [i for i in mine if located[i]] or mine     # "a nodule or mass in the left upper lobe" is one finding
        hits: list[ZoneHit] = []
        for i in mine:
            groups, spread = compared.get(i, ([], set()))
            if f in spread:
                hits.append(ZoneHit(_all_zones(f, lex, [side] if side else BOTH) | _named(f, groups, lex), "compared"))
            else:
                hits.append(_locate(f, i, [*located[:i], groups or located[i], *located[i + 1:]], own, lex,
                                    f not in no_share, side))
        zones: dict[str, bool] = {}
        for h in hits:
            for zone, inferred in h.zones.items():
                zones[zone] = zones.get(zone, True) and inferred
        rules_used = [h.rule for h in hits if h.zones] or ["invalid_zone"]
        out[f] = ZoneHit(zones, rules_used[0])
    return out


def _named(f: str, groups: list[_Group], lex: Lexicon) -> dict[str, bool]:
    """Only the zones that are named with side and level."""
    return {z: False for z, inferred in _own_zones(f, groups, lex).items() if not inferred}


def _with_side(g: _Group, side: str | None) -> _Group:
    return _Group({side}, g.levels, g.retro) if side and not g.sides else g


def _locate(f: str, i: int, located: list, own: list, lex: Lexicon, share: bool, side: str | None) -> ZoneHit:
    if located[i]:
        zones = _own_zones(f, located[i], lex)
        return ZoneHit(zones, "own" if zones else "invalid_zone")
    if share:
        for j in reversed(range(i)):                   # D15: the nearest located finding in front
            if located[j]:
                sides = _group_sides(located[j])
                if sides and sides != BOTH:
                    return ZoneHit(_all_zones(f, lex, sides), "shared_forward")
                break
        else:
            for j in range(i + 1, len(located)):       # Q5: the location comes after the list
                if located[j]:
                    sides = _group_sides([g for loc in own[j][1] for g in loc.groups])
                    if sides and sides != BOTH and not own[j][0]:
                        return ZoneHit(_all_zones(f, lex, sides), "shared_backward")
                    break
    if side:
        return ZoneHit(_all_zones(f, lex, [side]), "side_heading")
    return ZoneHit(_all_zones(f, lex), "unlocalised")


# ---------------------------------------------------------------------------------------------
# one study
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Mention:
    """One finding in one clause. Holds the sentence id, never the text."""

    sentence_id: int
    finding: str
    state: str
    zones: dict[str, bool]
    rule: str


@dataclass(frozen=True)
class StudyResult:
    """C06 rows of one study, counters for T1.B2, and why there are no rows (or None)."""

    rows: list[dict]
    counts: Counter
    reason: str | None
    section_type: str


def _row(study_id: str, finding: str, zone: str, support: list[Mention]) -> dict:
    """The C06 row of one zone. ``support`` holds the mentions behind the winning state."""
    return {"study_id": study_id, "finding": finding, "zone": zone,
            "state": support[0].state if support else "UNM",
            "zone_inferred": bool(support) and all(m.zones[zone] for m in support),
            "source": "text", "sentence_ids": sorted({m.sentence_id for m in support})}


def check_unm(rows: Iterable[dict], study_id: str) -> None:
    """Raise if a row claims a state without a sentence behind it, or an UNM row claims anything (guardrail)."""
    for r in rows:
        silent = not len(r["sentence_ids"])
        if silent != (r["state"] == "UNM") or (silent and (r["zone_inferred"] or r["source"] != "text")):
            raise UnmentionedError(f"study {study_id}: row ({r['finding']}, {r['zone']}) has state {r['state']} "
                                   f"with {len(r['sentence_ids'])} supporting sentences")


def aggregate(study_id: str, mentions: Sequence[Mention],
              imagenome: Iterable[tuple[str, str, str]] = ()) -> tuple[list[dict], Counter]:
    """All mentions of a study -> one row per valid (finding, zone) pair, and counters.

    POS beats UNC beats NEG; without a mention the row is UNM. ``imagenome`` holds
    (region, finding, POS or NEG) and replaces text POS or NEG only (D9).
    """
    lex = _get().lex
    counts = Counter(m.rule for m in mentions)
    rows: list[dict] = []
    for f, zones in lex.valid_pairs.items():
        of_f = [m for m in mentions if m.finding == f]
        spread = [m for m in of_f if m.rule in ("unlocalised", "compared")]
        for zone in zones:
            here = [m for m in of_f if zone in m.zones]
            win = max((m.state for m in here), key=STATE_ORDER.index, default="UNM")
            support = [m for m in here if m.state == win]
            rows.append(_row(study_id, f, zone, support))
            if win == "POS" and len(spread) < len(of_f) and all(m in spread for m in support):
                counts["added_pos_zones"] += 1
        if f == lex.heart.finding and rows[-1]["state"] == "UNC" and any(m.state == "NEG" for m in of_f):
            counts["heart_neg_lost"] += 1
    _override(rows, imagenome, lex, counts)
    check_unm(rows, study_id)
    return rows, counts


def _override(rows: list[dict], imagenome: Iterable[tuple[str, str, str]], lex: Lexicon, counts: Counter) -> None:
    by_key = {(r["finding"], r["zone"]): r for r in rows}
    best: dict[tuple[str, str], str] = {}
    for region, finding, state in imagenome:
        if state not in ("POS", "NEG") or finding not in lex.valid_pairs:
            raise ValueError(f"ImaGenome row must be POS or NEG for a known finding, got {state!r}, {finding!r}")
        zone = lex.imagenome_regions.get(region)
        if zone is None:
            counts["imagenome_unmapped"] += 1
        elif (finding, zone) not in by_key:
            counts["imagenome_invalid"] += 1
        else:
            best[(finding, zone)] = _best(best.get((finding, zone), "UNM"), state)
    for key, state in best.items():
        if by_key[key]["state"] in ("POS", "NEG"):
            by_key[key].update(state=state, source="imagenome", zone_inferred=False)
            counts["imagenome_used"] += 1
        else:
            counts["imagenome_text_kept"] += 1


def _with_heading_sides(text: str) -> list[tuple[str, str | None]]:
    """Every sentence with the side of the RIGHT LUNG or LEFT LUNG heading it stands under (F5). The heading counts
    until the next upper-case heading or the end of the paragraph."""
    st = _get()
    out: list[tuple[str, str | None]] = []
    for paragraph in text.split("\n"):
        side = None
        for s in sentences(paragraph):
            head = _HEADER.fullmatch(s)
            if head and head.group(1) == head.group(1).upper():
                side = st.lex.headers.side_headings.get(" ".join(head.group(1).lower().split()))
            out.append((s, side))
    return out


@dataclass(frozen=True)
class StudyText:
    """The clauses of one report as (sentence id, side of a RIGHT LUNG or LEFT LUNG heading, clause), what the
    layout looked like, and why there is nothing to read (or None)."""

    clauses: list[tuple[int, str | None, str]]
    counts: Counter
    section_type: str
    reason: str | None = None


def study_clauses(raw: str) -> StudyText:
    """Raw report -> clauses. There are none if the report has no usable text (no letters)."""
    parsed = parse_sections(raw)
    counts = Counter({f"section not read: {n}": 1 for n in parsed.not_read})
    counts["unlisted_headers"] += parsed.unlisted
    if not re.search(r"[A-Za-z]", parsed.text):
        return StudyText([], counts, parsed.section_type, "no usable text")
    read = _with_heading_sides(parsed.text)
    clauses = [(i, side, c) for i, (s, side) in enumerate(read) for c in split_clauses(s)]
    return StudyText(clauses, counts, parsed.section_type)


def label_study(study_id: str, text: StudyText, labels: Sequence[dict[str, str]],
                imagenome: Iterable[tuple[str, str, str]] = ()) -> StudyResult:
    """Rows and counters of one study. ``labels`` holds the states of each clause of ``text``."""
    if text.reason:
        return StudyResult([], text.counts, text.reason, text.section_type)
    lex = _get().lex
    counts = Counter(text.counts)
    mentions: list[Mention] = []
    extra = False
    for (i, side, clause), states in zip(text.clauses, labels, strict=True):
        extra |= lex.count_condition.name in states
        named = {f: s for f, s in states.items() if f in lex.valid_pairs and s != "UNM"}
        zones = assign_zone(clause, named, side)
        mentions += [Mention(i, f, s, zones[f].zones, zones[f].rule) for f, s in named.items()]
    rows, more = aggregate(study_id, mentions, imagenome)
    counts.update(more)
    if extra and not any(m.finding in lex.count_condition.without for m in mentions):
        counts["condition_alone"] += 1
    return StudyResult(rows, counts, None, text.section_type)


def read_study(study_id: str, raw: str, imagenome: Iterable[tuple[str, str, str]] = ()) -> StudyResult:
    """Read and label one raw report."""
    text = study_clauses(raw)
    return label_study(study_id, text, label_clauses([c for _, _, c in text.clauses]), imagenome)

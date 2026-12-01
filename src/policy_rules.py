"""The advisory desk's two rules, worked out in code before the model is asked anything.

Rule 1 (edition): a customer is covered by the edition of their product that was in use
when they bought or last renewed the policy. An edition is dated by the financial year
in its UIN (document_loader.parse_filename).

Rule 2 (regulation): where an IRDAI regulation and a policy wording disagree, the
regulation applies from the policy's first renewal after the regulation took effect.

Dates are handled as periods (first day, last day), because a question may give only a
month or a year. A rule is applied only when the whole period falls on one side of the
cut-off; otherwise the code says it cannot tell and both possibilities stay in the search.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from src.document_loader import parse_filename

# The assignment says to assume every question is asked on this day.
ASKED_ON = date(2026, 12, 1)

# When each IRDAI document took effect (Gazette page 21; Master Circular pages 2 and 4).
REGULATION_EFFECTIVE = {
    "IRDAI_Insurance-Products-Regulations-2024_Gazette.pdf": date(2024, 4, 1),
    "IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf": date(2024, 5, 29),
}

Period = tuple[date, date]

MONTHS = {name: i for i, name in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}

# Each pattern finds one way of writing a date. Order matters: the most specific first.
DATE_PATTERNS = [
    ("day", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{MONTH},?\s+(20\d\d)\b", re.I)),
    ("numeric", re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d\d)\b")),
    ("month", re.compile(rf"\b{MONTH},?\s+(20\d\d)\b", re.I)),
    ("ago", re.compile(r"\b(\d+|one|two|three|four|five|six) years? (?:ago|back)\b", re.I)),
    ("relative", re.compile(r"\b(last year|this year|last month|this month)\b", re.I)),
    ("year", re.compile(r"\b(20[12]\d)\b")),
]

RENEW_WORD = re.compile(r"renew", re.I)
BUY_WORD = re.compile(r"bought|buy|purchas|took|taken|start|began|issued|since|incept|commenc|opted|enrol", re.I)
ANNUAL_RENEWAL = re.compile(
    r"renew\w*[^.?!]{0,40}\b(every|each) year|renew\w*[^.?!]{0,30}\b(annually|yearly|regularly|on time)"
    r"|\b(every|each) year[^.?!]{0,30}renew|annual renewal", re.I)
NO_RENEWAL = re.compile(r"\b(never|not|no)\b[^.?!]{0,30}renew|n't[^.?!]{0,30}renew|first renewal is (due|coming)", re.I)
# Words about the customer's history. They help the rules, but only add noise to the search.
HISTORY_WORDS = re.compile(
    r"\b(bought|purchased|renew\w*|every year|each year|annually|yearly|years?|term|since|ago|last|month)\b", re.I)


@dataclass
class RuleResult:
    product_docs: list[str]                 # policy documents to search (one edition if decided)
    regulation_docs: list[str]              # IRDAI documents that definitely apply to this customer
    other_irdai_docs: list[str]             # IRDAI documents we cannot rule in or out
    notes: list[str] = field(default_factory=list)   # plain-English facts given to the model
    purchase: Period | None = None
    renewal: Period | None = None


def _month_period(year: int, month: int) -> Period:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _to_period(kind: str, m: re.Match) -> Period | None:
    """Turn one regex match into a (first day, last day) period."""
    try:
        if kind == "day":
            d = date(int(m.group(3)), MONTHS[m.group(2)[:3].lower()], int(m.group(1)))
            return d, d
        if kind == "numeric":  # Indian order: day/month/year
            d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            return d, d
        if kind == "month":
            return _month_period(int(m.group(2)), MONTHS[m.group(1)[:3].lower()])
        if kind == "ago":
            word = m.group(1).lower()
            years = NUMBER_WORDS.get(word) or int(word)
            centre = date(ASKED_ON.year - years, ASKED_ON.month, ASKED_ON.day)
            return centre - timedelta(days=183), centre + timedelta(days=183)
        if kind == "relative":
            phrase = m.group(1).lower()
            if phrase == "last year":
                return date(ASKED_ON.year - 1, 1, 1), date(ASKED_ON.year - 1, 12, 31)
            if phrase == "this year":
                return date(ASKED_ON.year, 1, 1), ASKED_ON
            if phrase == "last month":
                previous = ASKED_ON.replace(day=1) - timedelta(days=1)
                return _month_period(previous.year, previous.month)
            return ASKED_ON.replace(day=1), ASKED_ON
        year = int(m.group(1))
        return date(year, 1, 1), date(year, 12, 31)
    except (ValueError, KeyError):
        return None


def find_dates(question: str) -> list[tuple[int, int, Period]]:
    """Return (start, end, period) for every date written in the question, in reading order."""
    found: list[tuple[int, int, Period]] = []
    for kind, pattern in DATE_PATTERNS:
        for m in pattern.finditer(question):
            if any(m.start() < end and m.end() > start for start, end, _ in found):
                continue  # already covered by a more specific pattern
            period = _to_period(kind, m)
            if period:
                found.append((m.start(), m.end(), period))
    return sorted(found)


def read_history(question: str) -> tuple[Period | None, Period | None]:
    """Work out (purchase period, last renewal period) from the question text."""
    purchase, renewal = None, None
    no_renewal = bool(NO_RENEWAL.search(question))
    previous_end = 0
    for start, end, period in find_dates(question):
        before = question[previous_end:start]
        previous_end = end
        renew_at = max((m.start() for m in RENEW_WORD.finditer(before)), default=-1)
        buy_at = max((m.start() for m in BUY_WORD.finditer(before)), default=-1)
        is_renewal = renew_at > buy_at and not no_renewal
        if is_renewal:
            if period[0] <= ASKED_ON and (renewal is None or period[0] > renewal[0]):
                renewal = period  # keep the latest renewal that has already happened
        elif purchase is None or period[0] < purchase[0]:
            purchase = period

    if renewal is None and not no_renewal and ANNUAL_RENEWAL.search(question):
        renewal = _last_anniversary(purchase)
    return purchase, renewal


def _last_anniversary(purchase: Period | None) -> Period:
    """The most recent yearly renewal on or before ASKED_ON."""
    if purchase is None or purchase[1] - purchase[0] > timedelta(days=31):
        return ASKED_ON - timedelta(days=365), ASKED_ON   # sometime in the past twelve months
    month = purchase[0].month
    year = ASKED_ON.year if date(ASKED_ON.year, month, 1) <= ASKED_ON else ASKED_ON.year - 1
    if purchase[0] == purchase[1]:
        day = min(purchase[0].day, calendar.monthrange(year, month)[1])
        return date(year, month, day), date(year, month, day)
    return _month_period(year, month)


def _fy_start(doc_name: str) -> date | None:
    """First day of the financial year in which this edition was filed, from its UIN."""
    _, _, edition, filed_fy = parse_filename(Path(doc_name).stem)
    if edition is None or filed_fy is None:
        return None
    return date(int(filed_fy[:4]), 4, 1)


def choose_edition(product_docs: list[str], when: Period | None) -> tuple[list[str], str | None]:
    """Rule 1. Return the documents to search and a note for the model.

    The newer edition came into use at some point in its filing year. So a date before
    that year means the older edition, a date after that year means the newer one, and a
    date inside that year cannot be decided: both editions are then kept.
    """
    dated = sorted((s, d) for d in product_docs if (s := _fy_start(d)) is not None)
    if len(dated) < 2 or when is None:
        return product_docs, None
    for i in range(len(dated) - 1, 0, -1):
        fy_start, newer = dated[i]
        fy_end = date(fy_start.year + 1, 4, 1)
        older = dated[i - 1][1]
        if when[0] >= fy_end:
            return [newer], f"The customer's edition is {_edition_label(newer)}."
        if when[1] >= fy_start:
            return [older, newer], ("The date falls in the year the newer edition was filed, "
                                    "so either edition could apply.")
    oldest = dated[0][1]
    return [oldest], f"The customer's edition is {_edition_label(oldest)}."


def _edition_label(doc_name: str) -> str:
    _, _, edition, filed_fy = parse_filename(Path(doc_name).stem)
    return f"v{edition} (filed {filed_fy})"


def apply_rules(question: str, product_docs: list[str], irdai_docs: list[str]) -> RuleResult:
    """Apply both desk rules to one question."""
    purchase, renewal = read_history(question)
    result = RuleResult(product_docs=product_docs, regulation_docs=[], other_irdai_docs=list(irdai_docs),
                        purchase=purchase, renewal=renewal)
    if not product_docs:
        return result  # no product named: a general question about the rules

    result.product_docs, note = choose_edition(product_docs, renewal or purchase)
    if note:
        result.notes.append(note)

    if renewal is None and purchase is None:
        return result  # no dates given: we cannot tell whether the regulations apply

    result.other_irdai_docs = []
    for doc in irdai_docs:
        effective = REGULATION_EFFECTIVE.get(doc)
        if effective is None or (renewal and renewal[0] < effective <= renewal[1]):
            result.other_irdai_docs.append(doc)       # cannot decide
        elif renewal and renewal[0] >= effective:
            result.regulation_docs.append(doc)        # renewed after it took effect: it applies

    if result.regulation_docs:
        result.notes.append(
            "The policy was renewed after the IRDAI regulations took effect, so the regulations apply. "
            "If an IRDAI regulation passage and a policy wording passage disagree, "
            "answer from the IRDAI regulation passage.")
    elif not result.other_irdai_docs:
        result.notes.append(
            "The policy has not been renewed since the IRDAI regulations took effect, "
            "so answer from the policy wording.")
    return result


def without_history(question: str) -> str:
    """Remove dates and purchase/renewal words, which mislead keyword search."""
    text = question
    for start, end, _ in reversed(find_dates(question)):
        text = text[:start] + " " + text[end:]
    return HISTORY_WORDS.sub(" ", text)

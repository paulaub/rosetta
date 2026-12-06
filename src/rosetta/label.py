import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal

import pandas as pd
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rosetta.catalog import TableCatalog
from rosetta.classify import Layout, PageDraft, TextDraft
from rosetta.examples import Example
from rosetta.expressions import rename
from rosetta.figures import Candidate, InlineExpression, fixed_dates
from rosetta.metrics import scalar
from rosetta.naming import UniqueIds
from rosetta.numbers import extract_numbers, is_small_count, rounds_to
from rosetta.query import QueryError, TableQuery
from rosetta.spec import Formula, Metric, Slot

MAX_VALUES = 50
MAX_ATTEMPTS = 2

LABEL_PROMPT = """You read one passage of a document and the data tables it was written from.
For each number you are asked about, say how it is computed from the tables: an arithmetic
expression over named figures, each figure being a query on one table.

- The value must equal the number as written once rounded. Mind the units: a number written
  in thousands or millions while the table holds units needs a division, such as '/ 1000'; a
  percentage is given as written, 12 for 12%, so a change between two periods is
  '(latest - previous) / previous * 100'.
- Each query returns one value: one aggregation, such as a sum, and no group_by, even when
  the filters already leave a single row.
- Pick periods with the relative selectors '@latest', '@previous' or '@latest-N', never a
  fixed date, so that the same computation works on the next files.
- List in 'ignored' the numbers that are part of a name or a date, with no figure for them.
- Give no formula when the tables cannot produce the number."""


class TextFigure(BaseModel):
    number: str = Field(description="The number exactly as written in the passage, e.g. '77.7'.")
    name: str = Field(description="A short lowercase identifier for the figure.")
    description: str = Field(description="What the figure is, in a few words.")
    formula: InlineExpression | None = Field(
        default=None, description="How to compute it from the tables; null if they cannot."
    )


class TextFigures(BaseModel):
    figures: list[TextFigure] = Field(default_factory=list)
    ignored: list[str] = Field(
        default_factory=list,
        description="Numbers of the passage that are part of a name or a date, as written.",
    )


@dataclass(frozen=True)
class Labelled:
    """A number of a text that a query computes on every example."""

    name: str
    description: str
    candidate: Candidate
    decimals: int
    explained: dict[str, str]


@dataclass(frozen=True)
class LabelledText:
    slot: str
    figures: list[Labelled] = field(default_factory=list)
    ignored: dict[str, list[str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def label_text(
    model: BaseChatModel, draft: TextDraft, examples: Sequence[Example], language: str
) -> LabelledText:
    """Ask how the numbers of a text are computed; keep what the code finds on every example.

    The model reads the first example. A formula is kept when it gives, on the first example,
    the very number it was given for and, on every other example, a number the text cites.
    Rejected formulas are sent back once with the reason, for the model to correct them.
    """
    first = examples[0]
    asked = draft.uncovered.get(first.name, [])
    request = (
        f"Tables:\n{table_overview(first.bound.tables)}\n\n"
        f"Passage:\n{draft.texts[0]}\n\n"
        f"Numbers to explain: {', '.join(asked)}"
    )
    messages: list[BaseMessage] = [SystemMessage(LABEL_PROMPT), HumanMessage(request)]
    kept: dict[str, Labelled] = {}
    ignored: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            answer = TextFigures.model_validate(
                model.with_structured_output(TextFigures).invoke(messages)
            )
        except ValueError as error:
            if attempt == MAX_ATTEMPTS:
                problem = f"Text '{draft.slot}': no valid answer: {error}"
                return LabelledText(draft.slot, list(kept.values()), problems=[problem])
            messages = [
                *messages[:2],
                HumanMessage(f"Your answer was not valid: {error}\nAnswer again."),
            ]
            continue
        ignored += [
            number.text
            for written in answer.ignored
            for number in extract_numbers(written, language)
            if number.text in asked
        ]
        rejected = []
        for figure in answer.figures:
            written = [number.text for number in extract_numbers(figure.number, language)]
            if figure.formula is None or not written or written[0] not in asked:
                continue
            if written[0] in kept:
                continue
            checked = _check(figure, written[0], draft, examples, language)
            if isinstance(checked, Labelled):
                kept[written[0]] = checked
            else:
                rejected.append(f"- {written[0]}: {checked}")
        if not rejected:
            break
        messages = [
            *messages[:2],
            HumanMessage(
                "These formulas were rejected:\n"
                + "\n".join(rejected)
                + "\nGive corrected figures for these numbers only."
            ),
        ]
    return LabelledText(draft.slot, list(kept.values()), {first.name: ignored})


def _check(
    figure: TextFigure,
    number: str,
    draft: TextDraft,
    examples: Sequence[Example],
    language: str,
) -> Labelled | str:
    """The figure checked on every example, or why it is rejected, worded for the model."""
    assert figure.formula is not None
    candidate = _candidate(figure.formula)
    # A fixed date may fit every example by chance, as the month before the next one.
    dates = fixed_dates(candidate)
    if dates:
        return (
            f"it uses the fixed date {', '.join(dates)}; use '@latest', '@previous' or "
            "'@latest-N' instead"
        )
    if not _single_values(candidate):
        return (
            "a query returns rows rather than one value; give it one aggregation, such as a "
            "sum, with neither 'columns' nor 'group_by'"
        )
    explained = {}
    decimals = None
    for position, example in enumerate(examples):
        value = _value(candidate, example.bound.tables)
        if isinstance(value, str):
            return f"it cannot be computed: {value}"
        cited = [number] if position == 0 else draft.uncovered.get(example.name, [])
        match = _matching(value, cited, language)
        if match is None and position == 0:
            return f"it gives {value:f}, which does not round to {number}"
        if match is None:
            return f"it gives {value:f} on another example, a number its text does not cite"
        explained[example.name] = match[0]
        if decimals is None:
            decimals = match[1]
    assert decimals is not None
    return Labelled(figure.name, figure.description, candidate, decimals, explained)


def add_labels(layout: Layout, labelled: Sequence[LabelledText]) -> Layout:
    """Add the figures found for each text to the metrics it cites."""
    metrics = list(layout.metrics)
    ids = UniqueIds()
    for metric in metrics:
        ids.new(metric.name)
    by_slot = {text.slot: text for text in labelled}
    pages = []
    for page in layout.pages:
        slots: list[Slot | TextDraft] = []
        for draft in page.slots:
            if isinstance(draft, TextDraft) and draft.slot in by_slot:
                text = by_slot[draft.slot]
                names = [_add(figure, metrics, ids) for figure in text.figures]
                draft = _explained(draft, text, names)
            slots.append(draft)
        pages.append(PageDraft(page.title, slots))
    return replace(layout, metrics=metrics, pages=pages)


def uncovered_notes(layout: Layout, example: str) -> list[str]:
    """The numbers of each text, in the example the spec is learned from, that nothing explains."""
    notes = []
    for page in layout.pages:
        for draft in page.slots:
            if not isinstance(draft, TextDraft):
                continue
            numbers = unexplained(draft, example, layout.language)
            if numbers:
                notes.append(
                    f"Text '{draft.slot}' cites numbers no figure explains: " + ", ".join(numbers)
                )
    return notes


def unexplained(draft: TextDraft, example: str, language: str) -> list[str]:
    """Numbers of a text that no figure explains, small counts left aside as they need none."""
    return [
        number
        for number in draft.uncovered.get(example, [])
        if not all(is_small_count(cited) for cited in extract_numbers(number, language))
    ]


def table_overview(tables: TableCatalog) -> str:
    """Columns of every table, with the values of the columns that are not numbers."""
    parts = []
    for name in tables.names():
        frame = tables.get(name).frame
        lines = [f"Table '{name}', columns {[str(column) for column in frame.columns]}"]
        for column in frame.columns:
            if pd.api.types.is_numeric_dtype(frame[column]):
                continue
            values = sorted(str(value) for value in frame[column].dropna().unique())
            more = f" and {len(values) - MAX_VALUES} more" if len(values) > MAX_VALUES else ""
            lines.append(f"  {column}: {values[:MAX_VALUES]}{more}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _candidate(formula: InlineExpression) -> Candidate:
    # An expression that is a single name is just a query.
    name = formula.expression.strip()
    if name in formula.figures:
        return Candidate(query=formula.figures[name])
    return Candidate(formula=formula)


def _single_values(candidate: Candidate) -> bool:
    """Whether every query gives one value the way a spec metric does, not one row by chance."""
    queries = [candidate.query] if candidate.query is not None else []
    if candidate.formula is not None:
        queries += candidate.formula.figures.values()
    return all(Metric(name="figure", query=query).is_scalar for query in queries)


def _value(candidate: Candidate, tables: TableCatalog) -> Decimal | str:
    """The value of a candidate, or the error that prevents computing it."""
    try:
        value = float(scalar(candidate.compute(tables)))
    except (QueryError, ValueError, TypeError, KeyError) as error:
        return str(error)
    return "the result is empty" if math.isnan(value) else Decimal(repr(value))


def _matching(value: Decimal, cited: Sequence[str], language: str) -> tuple[str, int] | None:
    """The first cited number the value reads as, with its decimals."""
    for text in cited:
        for number in extract_numbers(text, language):
            for reading in number.readings:
                if rounds_to(reading, value):
                    return text, reading.decimals
    return None


def _add(figure: Labelled, metrics: list[Metric], ids: UniqueIds) -> str:
    candidate = figure.candidate
    if candidate.query is not None:
        same = _same_query(candidate.query, metrics)
        if same is not None:
            return same
        name = ids.new(figure.name)
        metrics.append(
            Metric(
                name=name,
                description=figure.description,
                query=candidate.query,
                decimals=figure.decimals,
            )
        )
        return name
    assert candidate.formula is not None
    names = {}
    for key, query in candidate.formula.figures.items():
        same = _same_query(query, metrics)
        if same is None:
            same = ids.new(f"{figure.name}_{key}")
            metrics.append(Metric(name=same, query=query))
        names[key] = same
    expression = rename(candidate.formula.expression, names)
    for metric in metrics:
        if metric.formula is not None and metric.formula.expression == expression:
            return metric.name
    name = ids.new(figure.name)
    metrics.append(
        Metric(
            name=name,
            description=figure.description,
            formula=Formula(expression=expression),
            decimals=figure.decimals,
        )
    )
    return name


def _same_query(query: TableQuery, metrics: Sequence[Metric]) -> str | None:
    return next((metric.name for metric in metrics if metric.query == query), None)


def _explained(draft: TextDraft, text: LabelledText, names: Sequence[str]) -> TextDraft:
    uncovered = {
        example: [
            number
            for number in numbers
            if all(figure.explained.get(example) != number for figure in text.figures)
            and number not in text.ignored.get(example, [])
        ]
        for example, numbers in draft.uncovered.items()
    }
    return replace(
        draft,
        metrics=list(dict.fromkeys([*draft.metrics, *names])),
        uncovered={example: numbers for example, numbers in uncovered.items() if numbers},
    )

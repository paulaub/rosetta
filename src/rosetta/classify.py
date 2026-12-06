import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from rosetta.examples import Example
from rosetta.expressions import rename
from rosetta.figures import FORMATS, Locale
from rosetta.formatting import ValueFormat
from rosetta.numbers import allowed_values, extract_numbers, is_small_count, supported
from rosetta.output import Block, ChartBlock, ImageBlock, TableBlock, TextBlock, ValueBlock
from rosetta.search import Found
from rosetta.spec import (
    ChartSlot,
    Formula,
    ImageSlot,
    Metric,
    Slot,
    StaticSlot,
    TableSlot,
    ValueSlot,
)

STATIC_MAX_CHARS = 60
FIGURE_MAX_WORDS = 2
_WORDS = re.compile(r"[^\W\d_]+")


@dataclass(frozen=True)
class TextDraft:
    """A text block to be rewritten on every run, before the model describes how."""

    slot: str
    target: str | None
    texts: list[str]
    metrics: list[str]
    uncovered: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class PageDraft:
    title: str
    slots: list[Slot | TextDraft]


@dataclass(frozen=True)
class Layout:
    language: str
    currency: str
    metrics: list[Metric]
    pages: list[PageDraft]
    notes: list[str]


def classify(examples: Sequence[Example], found: Mapping[str, Found]) -> Layout:
    """Decide what each block of the reference becomes in the spec, and record what is unknown."""
    language, currency = choose_locale(found)
    builder = _Builder(examples, found, (language, currency))
    pages = [
        PageDraft(page.title, [slot for block in page.blocks if (slot := builder.slot(block))])
        for page in examples[0].reference.pages
    ]
    builder.cite(pages)
    return Layout(language, currency, builder.metrics, pages, builder.notes)


def looks_like_figure(block: Block) -> bool:
    """Tables, charts and lines that are a number with at most a unit: '€8.4K', '12 orders'."""
    if isinstance(block, TableBlock | ChartBlock):
        return True
    if not isinstance(block, TextBlock | ValueBlock) or "\n" in block.text:
        return False
    numbers = extract_numbers(block.text, "en")
    rest = block.text
    for number in numbers:
        rest = rest.replace(number.text, " ")
    return bool(numbers) and len(_WORDS.findall(rest)) <= FIGURE_MAX_WORDS


def choose_locale(found: Mapping[str, Found]) -> Locale:
    """The language and currency that let the most figures read like the reference."""
    votes = Counter(locale for figure in found.values() for locale in figure.fits)
    if not votes:
        return ("en", "EUR")
    return max(votes, key=lambda locale: votes[locale])


def simplest(formats: frozenset[ValueFormat | None]) -> ValueFormat | None:
    return next(style for style in FORMATS if style in formats)


class _Builder:
    def __init__(
        self, examples: Sequence[Example], found: Mapping[str, Found], locale: Locale
    ) -> None:
        self.examples = examples
        self.found = found
        self.locale = locale
        self.metrics: list[Metric] = []
        self.notes: list[str] = []

    def blocks(self, slot: str) -> list[Block] | None:
        try:
            return [example.reference.block(slot) for example in self.examples]
        except KeyError:
            return None

    def slot(self, block: Block) -> Slot | TextDraft | None:
        blocks = self.blocks(block.slot)
        if blocks is None:
            self.notes.append(f"'{block.slot}' is not in every example; it is left out")
            return None
        figure = self.found.get(block.slot)
        if figure is not None and self.locale in figure.fits:
            return self.figure(block, figure)
        if isinstance(block, ImageBlock):
            return self.image(block)
        if isinstance(block, TextBlock | ValueBlock) and looks_like_figure(block):
            self.notes.append(
                f"No figure reproduces '{block.slot}' ({block.text}); it is left as it is"
            )
            return None
        if isinstance(block, TextBlock | ValueBlock):
            texts = [other.text for other in blocks if isinstance(other, TextBlock | ValueBlock)]
            return self.text(block, texts)
        kind = "table" if isinstance(block, TableBlock) else "chart"
        self.notes.append(f"No figure reproduces the {kind} '{block.slot}'; it is left as it is")
        return None

    def figure(self, block: Block, figure: Found) -> Slot | None:
        formats = [simplest(column) for column in figure.fits[self.locale]]
        metrics = figure.candidate.metrics(block.slot)
        main = metrics[-1]
        if isinstance(block, TableBlock | ChartBlock):
            if main.is_scalar:
                self.notes.append(f"'{block.slot}' needs a table but its figure is a single value")
                return None
            if isinstance(block, TableBlock):
                columns = figure.candidate.compute(self.examples[0].bound.tables).columns
                main = main.model_copy(
                    update={
                        "formats": {
                            str(name): style
                            for name, style in zip(columns, formats, strict=True)
                            if style is not None
                        }
                    }
                )
                self.metrics += [*metrics[:-1], main]
                return TableSlot(id=block.slot, kind="table", metric=main.name, target=block.target)
            self.metrics += metrics
            return ChartSlot(
                id=block.slot,
                kind="chart",
                metric=main.name,
                chart=block.chart,
                category_format=formats[0],
                target=block.target,
            )
        if not main.is_scalar:
            self.notes.append(f"'{block.slot}' shows one value but its figure is a table")
            return None
        self.metrics.append(self.reuse(metrics).model_copy(update={"format": formats[0]}))
        label = block.label if isinstance(block, ValueBlock) else ""
        return ValueSlot(
            id=block.slot, kind="value", metric=main.name, label=label, target=block.target
        )

    def reuse(self, metrics: list[Metric]) -> Metric:
        """Point a formula at figures already defined with the same query, add the others."""
        *operands, main = metrics
        if main.formula is None:
            return main
        names: dict[str, str] = {}
        for operand in operands:
            same = next((known for known in self.metrics if known.query == operand.query), None)
            if same is None:
                self.metrics.append(operand)
            else:
                names[operand.name] = same.name
        formula = Formula(expression=rename(main.formula.expression, names))
        return main.model_copy(update={"formula": formula})

    def image(self, block: ImageBlock) -> Slot | None:
        roles = list(self.examples[0].bound.images)
        same = [
            role
            for role in roles
            if all(
                example.bound.images[role].data == _data(example, block.slot)
                for example in self.examples
            )
        ]
        if not same and len(roles) == 1:
            same = roles
            self.notes.append(f"Image '{block.slot}' is assumed to be '{roles[0]}', the only image")
        if not same:
            self.notes.append(f"No input image matches '{block.slot}'; it is left as it is")
            return None
        return ImageSlot(id=block.slot, kind="image", input=same[0], target=block.target)

    def text(self, block: Block, texts: list[str]) -> Slot | TextDraft:
        same_everywhere = len(self.examples) > 1 and len(set(texts)) == 1
        one_short_line = (
            len(self.examples) == 1
            and "\n" not in texts[0]
            and len(texts[0]) <= STATIC_MAX_CHARS
            and not extract_numbers(texts[0], self.locale[0])
        )
        if same_everywhere or one_short_line:
            return StaticSlot(id=block.slot, kind="static", text=texts[0], target=block.target)
        return TextDraft(slot=block.slot, target=block.target, texts=texts, metrics=[])

    def cite(self, pages: list[PageDraft]) -> None:
        """Fill each text with the shown figures it cites; list its other numbers by example."""
        shown = {
            slot.id: slot.metric
            for page in pages
            for slot in page.slots
            if isinstance(slot, ValueSlot | TableSlot)
        }
        language = self.locale[0]
        for page in pages:
            for index, draft in enumerate(page.slots):
                if not isinstance(draft, TextDraft):
                    continue
                cited: list[str] = []
                uncovered: dict[str, list[str]] = {}
                for example, text in zip(self.examples, draft.texts, strict=True):
                    allowed = {
                        metric: allowed_values(_texts(example.reference.block(slot)), language)
                        for slot, metric in shown.items()
                    }
                    for number in extract_numbers(text, language):
                        # Any figure supports a small count, so none can be said to be cited.
                        if is_small_count(number):
                            uncovered.setdefault(example.name, []).append(number.text)
                            continue
                        owners = [
                            metric
                            for metric, values in allowed.items()
                            if any(supported(reading, values) for reading in number.readings)
                        ]
                        cited += owners
                        if not owners:
                            uncovered.setdefault(example.name, []).append(number.text)
                page.slots[index] = TextDraft(
                    draft.slot,
                    draft.target,
                    draft.texts,
                    list(dict.fromkeys(cited)),
                    uncovered,
                )


def _data(example: Example, slot: str) -> bytes:
    block = example.reference.block(slot)
    return block.data if isinstance(block, ImageBlock) else b""


def _texts(block: Block) -> list[str]:
    if isinstance(block, TextBlock | ValueBlock):
        return [block.text]
    if isinstance(block, TableBlock):
        return [cell for row in block.rows for cell in row]
    return []

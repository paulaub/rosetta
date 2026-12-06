import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rosetta.classify import Layout, TextDraft
from rosetta.examples import Example
from rosetta.numbers import allowed_values, extract_numbers, is_small_count, supported
from rosetta.output import TableBlock, TextBlock, ValueBlock
from rosetta.spec import TableSlot, TextSlot, ValueSlot

EXCERPT_CHARS = 600
LENGTH_MARGIN = 1.2
MAX_INSTRUCTION_WORDS = 60
MAX_ATTEMPTS = 2

DESCRIBE_PROMPT = f"""You describe how a text of a document is written, so that it can be written
again from new figures. You get the text as it appears in each example, the figures it cites and
the documents available as context.

Write instructions a writer can follow on new data: what the text covers, in which order, its
tone and its length in sentences. Answer in plain prose, one to three sentences and at most
{MAX_INSTRUCTION_WORDS} words, without headings, lists or Markdown. Never copy a figure, a date or
a name that belongs to one example. List the documents the text draws on, if any."""

_MARKDOWN = re.compile(r"\*\*|__|^\s*(?:#|[-*+] |\d+\. )", re.MULTILINE)


@dataclass(frozen=True)
class DescribedText:
    slot: TextSlot
    problems: list[str]


class TextDescription(BaseModel):
    """How to write a text block again on new data."""

    instructions: str = Field(
        description="What the text says and how, in one to three sentences, with no figure, "
        "date or name taken from the examples."
    )
    inputs: list[str] = Field(
        default_factory=list,
        description="Roles of the documents the text draws on, chosen from the list given.",
    )


def describe_text(
    model: BaseChatModel, draft: TextDraft, examples: Sequence[Example], layout: Layout
) -> DescribedText:
    """Turn a text block into a slot the apply graph can write, with instructions from the model.

    The instructions are checked like a written text: one rewrite is asked when they are long,
    formatted or copy a figure; problems that remain are returned for the learn report.
    """
    messages = describe_messages(draft, examples, layout)
    writer = model.with_structured_output(TextDescription)
    for _ in range(MAX_ATTEMPTS):
        description = TextDescription.model_validate(writer.invoke(messages))
        instructions = description.instructions.strip()
        problems = instruction_problems(instructions, draft.texts, layout.language)
        if not problems:
            break
        messages = [
            *messages[:2],
            HumanMessage(
                f"Your instructions were:\n{instructions}\n\n"
                + " ".join(problems)
                + " Rewrite them."
            ),
        ]
    roles = list(examples[0].bound.documents)
    slot = TextSlot(
        id=draft.slot,
        kind="text",
        instructions=instructions,
        metrics=draft.metrics,
        inputs=[role for role in dict.fromkeys(description.inputs) if role in roles],
        max_chars=max_chars(draft.texts),
        target=draft.target,
    )
    return DescribedText(slot, [f"Instructions of '{draft.slot}': {p}" for p in problems])


def instruction_problems(instructions: str, texts: Sequence[str], language: str) -> list[str]:
    """What makes instructions unfit to be replayed on new data."""
    problems = []
    words = len(instructions.split())
    if words > MAX_INSTRUCTION_WORDS:
        problems.append(f"They have {words} words; the limit is {MAX_INSTRUCTION_WORDS}.")
    if "\n" in instructions or _MARKDOWN.search(instructions):
        problems.append("Write plain sentences, without headings, lists or Markdown.")
    allowed = allowed_values(texts, language)
    copied = [
        number.text
        for number in extract_numbers(instructions, language)
        if not is_small_count(number)
        and any(supported(reading, allowed) for reading in number.readings)
    ]
    if copied:
        problems.append(
            f"These numbers come from the examples: {', '.join(dict.fromkeys(copied))}. "
            "Describe the figures without their values."
        )
    return problems


def describe_messages(
    draft: TextDraft, examples: Sequence[Example], layout: Layout
) -> list[BaseMessage]:
    sections = [
        "Text in each example:\n"
        + "\n".join(
            f"- {example.name}: {text}" for example, text in zip(examples, draft.texts, strict=True)
        )
    ]
    figures = _figure_lines(draft, examples, layout)
    if figures:
        sections.append("Figures it cites, as shown in each example:\n" + "\n".join(figures))
    documents = [
        f"- {role}: {' '.join(document.text.split())[:EXCERPT_CHARS]}"
        for role, document in examples[0].bound.documents.items()
    ]
    if documents:
        sections.append(f"Documents of example '{examples[0].name}':\n" + "\n".join(documents))
    return [SystemMessage(content=DESCRIBE_PROMPT), HumanMessage(content="\n\n".join(sections))]


def max_chars(texts: Sequence[str]) -> int:
    """Leave some room above the longest example, rounded up to ten characters."""
    return math.ceil(max(len(text) for text in texts) * LENGTH_MARGIN / 10) * 10


def _figure_lines(draft: TextDraft, examples: Sequence[Example], layout: Layout) -> list[str]:
    shown = {
        slot.metric: slot.id
        for page in layout.pages
        for slot in page.slots
        if isinstance(slot, ValueSlot | TableSlot)
    }
    lines = []
    for metric in draft.metrics:
        slot = shown.get(metric)
        if slot is None:
            continue
        readings = []
        for example in examples:
            block = example.reference.block(slot)
            if isinstance(block, TextBlock | ValueBlock):
                readings.append(f"{block.text} ({example.name})")
            elif isinstance(block, TableBlock):
                rows = "; ".join(", ".join(row) for row in block.rows)
                readings.append(f"{rows} ({example.name})")
        lines.append(f"- {metric}: " + " | ".join(readings))
    return lines

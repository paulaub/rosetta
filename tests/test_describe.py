from dataclasses import replace
from pathlib import Path

from fakes import ToolCallingChatModel, call, turns
from langchain_core.messages import AIMessage, HumanMessage
from sales_examples import example

from rosetta.classify import Layout, TextDraft, classify
from rosetta.describe import (
    DESCRIBE_PROMPT,
    MAX_INSTRUCTION_WORDS,
    describe_messages,
    describe_text,
    instruction_problems,
    max_chars,
)
from rosetta.documents import Document
from rosetta.examples import Example
from rosetta.figures import locales_for
from rosetta.output import TextBlock
from rosetta.search import find_obvious

NOVEMBER = [9000, 8100, 4800, 3600.5]
DECEMBER = [4800, 3600.5, 8600, 4600]


def examples() -> list[Example]:
    memo = Document(
        "board_memo", Path("board_memo.docx"), "docx", ["A new   laptop contract\nwas signed."]
    )
    items = [
        example(
            "november",
            NOVEMBER,
            [
                TextBlock(slot="kpi", text="€8.4K"),
                TextBlock(slot="comment", text="Revenue fell to €8.4K."),
            ],
        ),
        example(
            "december",
            DECEMBER,
            [
                TextBlock(slot="kpi", text="€13.2K"),
                TextBlock(slot="comment", text="Revenue rose to €13.2K after a new contract."),
            ],
            ("2026-11-01", "2026-12-01"),
        ),
    ]
    return [
        replace(item, bound=replace(item.bound, documents={"board_memo": memo})) for item in items
    ]


def draft_and_layout(items: list[Example]) -> tuple[TextDraft, Layout]:
    layout = classify(
        items, find_obvious(items, ["kpi", "comment"], locales_for(i.reference for i in items))
    )
    [draft] = [slot for slot in layout.pages[0].slots if isinstance(slot, TextDraft)]
    return draft, layout


def test_the_model_describes_the_text_and_picks_its_documents() -> None:
    items = examples()
    draft, layout = draft_and_layout(items)
    answer = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "TextDescription",
                "args": {
                    "instructions": "Comment on the revenue of the latest month in one sentence.",
                    "inputs": ["board_memo", "unknown", "board_memo"],
                },
                "id": "call_1",
            }
        ],
    )
    model = ToolCallingChatModel(respond=lambda messages: answer)

    described = describe_text(model, draft, items, layout)

    assert described.problems == []
    slot = described.slot
    assert slot.id == "comment"
    assert slot.instructions == "Comment on the revenue of the latest month in one sentence."
    assert slot.metrics == ["kpi"]
    assert slot.inputs == ["board_memo"]
    assert slot.max_chars == 60


def test_the_messages_show_texts_figures_and_documents() -> None:
    items = examples()
    draft, layout = draft_and_layout(items)

    human = describe_messages(draft, items, layout)[1]

    assert isinstance(human, HumanMessage)
    assert human.text == (
        "Text in each example:\n"
        "- november: Revenue fell to €8.4K.\n"
        "- december: Revenue rose to €13.2K after a new contract.\n"
        "\n"
        "Figures it cites, as shown in each example:\n"
        "- kpi: €8.4K (november) | €13.2K (december)\n"
        "\n"
        "Documents of example 'november':\n"
        "- board_memo: A new laptop contract was signed."
    )


def test_the_prompt_states_the_word_limit() -> None:
    assert f"at most\n{MAX_INSTRUCTION_WORDS} words" in DESCRIBE_PROMPT


def test_length_limits_leave_room_above_the_longest_text() -> None:
    assert max_chars(["x" * 100, "x" * 41]) == 120
    assert max_chars(["x" * 9]) == 20


LONG = "**Coverage:** revenue.\n**Tone:** formal. " + "word " * 70
GOOD = "Comment on the latest month revenue in one sentence."


def test_long_or_formatted_instructions_are_rewritten_once() -> None:
    items = examples()
    draft, layout = draft_and_layout(items)
    model = ToolCallingChatModel(
        respond=turns(
            call("TextDescription", 1, instructions=LONG),
            call("TextDescription", 2, instructions=GOOD),
        )
    )

    described = describe_text(model, draft, items, layout)

    assert (described.slot.instructions, described.problems) == (GOOD, [])
    assert len(model.calls) == 2
    feedback = model.calls[1][-1]
    assert isinstance(feedback, HumanMessage)
    assert feedback.text.startswith("Your instructions were:\n**Coverage:**")
    assert feedback.text.endswith(
        "They have 74 words; the limit is 60. "
        "Write plain sentences, without headings, lists or Markdown. Rewrite them."
    )


def test_problems_that_remain_are_reported() -> None:
    items = examples()
    draft, layout = draft_and_layout(items)
    model = ToolCallingChatModel(
        respond=turns(call("TextDescription", 1, instructions="Say revenue reached €8.4K."))
    )

    described = describe_text(model, draft, items, layout)

    assert len(model.calls) == 2
    assert described.slot.instructions == "Say revenue reached €8.4K."
    assert described.problems == [
        "Instructions of 'comment': These numbers come from the examples: 8.4. "
        "Describe the figures without their values."
    ]


def test_counts_and_unrelated_numbers_are_fine_in_instructions() -> None:
    assert instruction_problems("Write 2 sentences.", ["Revenue fell to €8.4K."], "en") == []

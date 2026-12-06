from dataclasses import replace
from pathlib import Path

import pytest
from sales_examples import example

from rosetta.classify import Layout, TextDraft, choose_locale, classify, looks_like_figure
from rosetta.examples import Example
from rosetta.figures import locales_for
from rosetta.images import Image
from rosetta.output import Block, ChartBlock, ImageBlock, TableBlock, TextBlock, ValueBlock
from rosetta.search import find_obvious
from rosetta.spec import ChartSlot, ImageSlot, StaticSlot, TableSlot, ValueSlot

NOVEMBER = [9000, 8100, 4800, 3600.5]
DECEMBER = [4800, 3600.5, 8600, 4600]
PICTURE = b"\x89PNG picture"


def reference(
    kpi: str,
    change: str,
    comment: str,
    regions: list[list[str]],
    months: list[str],
    trend: list[float],
) -> list[Block]:
    return [
        TextBlock(slot="title", target="shape:Title", text="Sales review"),
        TextBlock(slot="kpi", target="shape:KPI", text=kpi),
        ValueBlock(slot="change", text=change, label="vs previous month"),
        TextBlock(slot="comment", target="shape:Comment", text=comment),
        TableBlock(slot="regions", columns=["Region", "Revenue"], rows=regions),
        ChartBlock(slot="trend", chart="line", categories=months, series={"revenue": trend}),
        ImageBlock(slot="visual", name="chart.png", mime_type="image/png", data=PICTURE),
    ]


def with_picture(item: Example) -> Example:
    picture = Image("chart", Path("chart.png"), "image/png", 8, 8, PICTURE)
    return replace(item, bound=replace(item.bound, images={"chart": picture}))


def examples() -> list[Example]:
    november = example(
        "november",
        NOVEMBER,
        reference(
            "€8.4K",
            "-50.9%",
            "Revenue fell 50.9% to €8.4K across 2 regions. North leads with €4.8K, far from €99K.",
            [["North", "€4.8K"], ["South", "€3.6K"]],
            ["October 2026", "November 2026"],
            [17100.0, 8400.5],
        ),
    )
    december = example(
        "december",
        DECEMBER,
        reference(
            "€13.2K",
            "+57.1%",
            "Revenue rose 57.1% to €13.2K. North leads with €8.6K.",
            [["North", "€8.6K"], ["South", "€4.6K"]],
            ["November 2026", "December 2026"],
            [8400.5, 13200.0],
        ),
        ("2026-11-01", "2026-12-01"),
    )
    return [with_picture(november), with_picture(december)]


def learn_layout(items: list[Example]) -> Layout:
    slots = [block.slot for block in items[0].reference.blocks()]
    locales = locales_for(item.reference for item in items)
    return classify(items, find_obvious(items, slots, locales))


def test_every_block_gets_the_slot_that_reproduces_it() -> None:
    layout = learn_layout(examples())

    assert (layout.language, layout.currency) == ("en", "EUR")
    title, kpi, change, comment, regions, trend, visual = layout.pages[0].slots
    assert title == StaticSlot(id="title", kind="static", text="Sales review", target="shape:Title")
    assert kpi == ValueSlot(id="kpi", kind="value", metric="kpi", target="shape:KPI")
    assert change == ValueSlot(
        id="change", kind="value", metric="change", label="vs previous month"
    )
    assert regions == TableSlot(id="regions", kind="table", metric="regions")
    assert trend == ChartSlot(
        id="trend", kind="chart", metric="trend", chart="line", category_format="month"
    )
    assert visual == ImageSlot(id="visual", kind="image", input="chart")

    metrics = {metric.name: metric for metric in layout.metrics}
    assert list(metrics) == ["kpi", "change_previous", "change", "regions", "trend"]
    formula = metrics["change"].formula
    assert formula is not None and formula.expression == "(kpi - change_previous) / change_previous"
    assert metrics["kpi"].format == "compact_currency"
    assert metrics["change"].format == "percent_signed"
    assert metrics["regions"].formats == {"revenue": "compact_currency"}

    assert isinstance(comment, TextDraft)
    assert comment.metrics == ["change", "kpi", "regions"]
    assert comment.uncovered == {"november": ["2", "99"]}


def test_with_one_example_short_lines_without_numbers_stay_fixed() -> None:
    november = examples()[0]

    layout = learn_layout([november])

    slots = {
        slot.id if not isinstance(slot, TextDraft) else slot.slot: slot
        for slot in layout.pages[0].slots
    }
    assert isinstance(slots["title"], StaticSlot)
    assert isinstance(slots["comment"], TextDraft)


def test_blocks_nobody_can_explain_are_reported() -> None:
    items = examples()
    stray = TableBlock(slot="stray", columns=["a"], rows=[["x"]])
    items = [
        replace(
            item,
            reference=replace(
                item.reference,
                pages=[
                    replace(
                        item.reference.pages[0], blocks=[*item.reference.pages[0].blocks, stray]
                    )
                ],
            ),
        )
        for item in items
    ]

    layout = learn_layout(items[:1])

    assert "No figure reproduces the table 'stray'; it is left as it is" in layout.notes
    assert all(getattr(slot, "id", None) != "stray" for slot in layout.pages[0].slots)


def test_without_figures_the_locale_defaults_to_english_and_euro() -> None:
    assert choose_locale({}) == ("en", "EUR")


def test_a_number_no_figure_explains_is_left_as_it_is() -> None:
    items = [
        replace(
            item,
            reference=replace(
                item.reference,
                pages=[
                    replace(
                        item.reference.pages[0],
                        blocks=[*item.reference.pages[0].blocks, TextBlock(slot="odd", text=text)],
                    )
                ],
            ),
        )
        for item, text in zip(examples(), ["€4.1K", "€7.7K"], strict=True)
    ]

    layout = learn_layout(items)

    assert "No figure reproduces 'odd' (€4.1K); it is left as it is" in layout.notes
    assert all(getattr(slot, "id", None) != "odd" for slot in layout.pages[0].slots)


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (TextBlock(slot="a", text="€8.4K"), True),
        (TextBlock(slot="a", text="+57.4%"), True),
        (TextBlock(slot="a", text="Sales review"), False),
        (TextBlock(slot="a", text="Revenue rose 57.4% in December, driven by the North."), False),
        (TableBlock(slot="a", columns=["x"], rows=[]), True),
        (ImageBlock(slot="a", name="a.png", mime_type="image/png", data=b""), False),
    ],
)
def test_what_looks_like_a_figure(block: Block, expected: bool) -> None:
    assert looks_like_figure(block) is expected


def test_a_short_sentence_with_a_number_is_a_text() -> None:
    assert not looks_like_figure(TextBlock(slot="a", text="Revenue fell to €8.4K."))
    assert looks_like_figure(TextBlock(slot="a", text="12 orders"))


def test_a_labelled_value_is_a_figure_only_when_it_shows_a_number() -> None:
    assert looks_like_figure(ValueBlock(slot="a", text="€99.9K", label="Mystery"))
    assert not looks_like_figure(ValueBlock(slot="a", text="Finance", label="Owner"))

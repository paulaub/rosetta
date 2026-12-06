from typing import Any

from fakes import ToolCallingChatModel, call, turns
from langchain_core.messages import AIMessage
from sales_examples import example

from rosetta.classify import Layout, PageDraft, TextDraft
from rosetta.examples import Example
from rosetta.label import add_labels, label_text, table_overview, uncovered_notes
from rosetta.output import TextBlock

NOVEMBER_TEXT = "Revenue reached 8.4 thousand, against 17.1 thousand a month earlier."
DECEMBER_TEXT = "Revenue reached 13.2 thousand, against 8.4 thousand a month earlier."


def total(period: str) -> dict[str, Any]:
    return {
        "table": "sales",
        "filters": [{"column": "month", "op": "eq", "value": period}],
        "aggregations": [{"column": "revenue", "function": "sum"}],
    }


NORTH = {"column": "region", "op": "eq", "value": "North"}
LATEST = {"expression": "revenue / 1000", "figures": {"revenue": total("@latest")}}
PREVIOUS = {"expression": "revenue / 1000", "figures": {"revenue": total("@previous")}}


def examples() -> list[Example]:
    november = example(
        "november", [9000, 8100, 4800, 3600.5], [TextBlock(slot="comment", text=NOVEMBER_TEXT)]
    )
    december = example(
        "december",
        [4800, 3600.5, 8600, 4600],
        [TextBlock(slot="comment", text=DECEMBER_TEXT)],
        months=("2026-11-01", "2026-12-01"),
    )
    return [november, december]


def draft() -> TextDraft:
    return TextDraft(
        slot="comment",
        target=None,
        texts=[NOVEMBER_TEXT, DECEMBER_TEXT],
        metrics=[],
        uncovered={"november": ["8.4", "17.1"], "december": ["13.2", "8.4"]},
    )


def answer(*figures: dict[str, Any]) -> ToolCallingChatModel:
    return ToolCallingChatModel(respond=turns(call("TextFigures", figures=list(figures))))


def figure(number: str, name: str, formula: dict[str, Any] | None) -> dict[str, Any]:
    description = f"{name} in thousands"
    return {"number": number, "name": name, "description": description, "formula": formula}


def test_a_formula_that_holds_on_every_example_is_kept() -> None:
    model = answer(figure("8.4", "revenue", LATEST), figure("17.1", "previous", PREVIOUS))

    labelled = label_text(model, draft(), examples(), "en")

    assert [item.name for item in labelled.figures] == ["revenue", "previous"]
    assert labelled.figures[0].explained == {"november": "8.4", "december": "13.2"}
    assert labelled.figures[0].decimals == 1
    assert labelled.problems == []
    request = model.calls[0][-1].text
    assert "Numbers to explain: 8.4, 17.1" in request
    assert "Table 'sales'" in request


def test_a_formula_must_give_the_number_it_was_given_for() -> None:
    labelled = label_text(answer(figure("17.1", "revenue", LATEST)), draft(), examples(), "en")

    assert labelled.figures == []
    assert labelled.problems == []


def test_a_formula_that_fails_on_another_example_is_dropped() -> None:
    north = {**total("@previous"), "filters": [*total("@previous")["filters"], NORTH]}
    lucky = {"expression": "(revenue - 600) / 1000", "figures": {"revenue": north}}

    labelled = label_text(answer(figure("8.4", "revenue", lucky)), draft(), examples(), "en")

    assert labelled.figures == []


def test_a_formula_with_a_fixed_date_is_dropped() -> None:
    fixed = {"expression": "revenue / 1000", "figures": {"revenue": total("2026-11-01")}}

    labelled = label_text(answer(figure("8.4", "revenue", fixed)), draft(), examples(), "en")

    assert labelled.figures == []


def test_a_query_must_aggregate_to_one_value() -> None:
    latest = {"column": "month", "op": "eq", "value": "@latest"}

    def row(region: str) -> dict[str, Any]:
        where = [latest, {"column": "region", "op": "eq", "value": region}]
        return {"table": "sales", "filters": where, "columns": ["revenue"]}

    rows = {
        "expression": "(north + south) / 1000",
        "figures": {"north": row("North"), "south": row("South")},
    }

    labelled = label_text(answer(figure("8.4", "revenue", rows)), draft(), examples(), "en")

    assert labelled.figures == []


def test_a_rejected_formula_is_sent_back_once_with_the_reason() -> None:
    both = {**total("@previous"), "columns": ["revenue"]}
    invalid = {"expression": "revenue / 1000", "figures": {"revenue": both}}
    model = ToolCallingChatModel(
        respond=turns(
            call(
                "TextFigures",
                figures=[figure("8.4", "revenue", LATEST), figure("17.1", "previous", invalid)],
            ),
            call("TextFigures", 2, figures=[figure("17.1", "previous", PREVIOUS)]),
        )
    )

    labelled = label_text(model, draft(), examples(), "en")

    assert [item.name for item in labelled.figures] == ["revenue", "previous"]
    feedback = model.calls[1][-1].text
    assert feedback.startswith("These formulas were rejected:\n- 17.1: it cannot be computed:")
    assert "either columns or aggregations" in feedback
    assert len(model.calls) == 2


def test_the_reason_names_the_value_obtained() -> None:
    model = answer(figure("17.1", "revenue", LATEST))

    label_text(model, draft(), examples(), "en")

    assert "- 17.1: it gives 8.4005, which does not round to 17.1" in model.calls[1][-1].text
    assert len(model.calls) == 2


def test_an_invalid_answer_becomes_a_problem() -> None:
    model = ToolCallingChatModel(respond=turns(AIMessage("I cannot tell.")))

    labelled = label_text(model, draft(), examples(), "en")

    assert labelled.figures == []
    assert labelled.problems[0].startswith("Text 'comment': no valid answer")
    assert len(model.calls) == 2


def test_an_invalid_answer_is_asked_again_once() -> None:
    model = ToolCallingChatModel(
        respond=turns(
            AIMessage("I cannot tell."),
            call("TextFigures", figures=[figure("8.4", "revenue", LATEST)]),
        )
    )

    labelled = label_text(model, draft(), examples(), "en")

    assert [item.name for item in labelled.figures] == ["revenue"]
    assert labelled.problems == []
    assert model.calls[1][-1].text.startswith("Your answer was not valid:")


def test_labels_become_metrics_cited_by_the_text() -> None:
    model = answer(figure("8.4", "revenue", LATEST))
    labelled = label_text(model, draft(), examples(), "en")
    layout = Layout("en", "EUR", [], [PageDraft("", [draft()])], [])

    updated = add_labels(layout, [labelled])

    [text] = updated.pages[0].slots
    assert isinstance(text, TextDraft)
    assert [metric.name for metric in updated.metrics] == ["revenue_revenue", "revenue"]
    revenue = updated.metrics[1]
    assert revenue.formula is not None and revenue.formula.expression == "revenue_revenue / 1000"
    assert (revenue.description, revenue.decimals) == ("revenue in thousands", 1)
    assert text.metrics == ["revenue"]
    assert text.uncovered == {"november": ["17.1"], "december": ["8.4"]}
    assert uncovered_notes(updated, "november") == [
        "Text 'comment' cites numbers no figure explains: 17.1"
    ]


def test_numbers_in_a_name_or_a_date_are_not_reported() -> None:
    reply = call(
        "TextFigures", figures=[figure("8.4", "revenue", LATEST)], ignored=["17.1", "2026"]
    )
    model = ToolCallingChatModel(respond=turns(reply))
    layout = Layout("en", "EUR", [], [PageDraft("", [draft()])], [])

    labelled = label_text(model, draft(), examples(), "en")
    updated = add_labels(layout, [labelled])

    assert labelled.ignored == {"november": ["17.1"]}
    [text] = updated.pages[0].slots
    assert isinstance(text, TextDraft)
    assert text.uncovered == {"december": ["8.4"]}
    assert uncovered_notes(updated, "november") == []


def test_the_overview_lists_columns_and_labels() -> None:
    overview = table_overview(examples()[0].bound.tables)

    assert "Table 'sales', columns ['month', 'region', 'revenue']" in overview
    assert "  region: ['North', 'South']" in overview


def test_small_numbers_are_labelled_to_the_unit() -> None:
    rate = TextDraft(
        slot="rate",
        target=None,
        texts=["The margin stays at 6%.", "The margin stays at 6%."],
        metrics=[],
        uncovered={"november": ["6"], "december": ["6"]},
    )
    six = {"expression": "revenue / revenue * 6", "figures": {"revenue": total("@latest")}}
    seven = {"expression": "revenue / revenue * 7", "figures": {"revenue": total("@latest")}}

    kept = label_text(answer(figure("6", "margin", six)), rate, examples(), "en")
    dropped = label_text(answer(figure("6", "margin", seven)), rate, examples(), "en")

    assert [item.explained for item in kept.figures] == [{"november": "6", "december": "6"}]
    assert dropped.figures == []


def test_small_counts_left_unexplained_are_not_reported() -> None:
    counted = TextDraft(
        slot="comment",
        target=None,
        texts=["Sales grew in 2 regions, far from 99."],
        metrics=[],
        uncovered={"november": ["2", "99"]},
    )
    layout = Layout("en", "EUR", [], [PageDraft("", [counted])], [])

    assert uncovered_notes(layout, "november") == [
        "Text 'comment' cites numbers no figure explains: 99"
    ]

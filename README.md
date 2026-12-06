![rosetta. Learn it once. Replay anytime.](docs/banner.png)

[![CI](https://github.com/Robotv2/rosetta/actions/workflows/ci.yml/badge.svg)](https://github.com/Robotv2/rosetta/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-6b7076)
[![License: MIT](https://img.shields.io/badge/license-MIT-6b7076)](LICENSE)

Rosetta is an AI agent that learns how a report is made and then writes the next one. Give it
a few past reports with the files they were built from, whatever their format: it works out
where each figure comes from, saves that as a reusable spec, and replays the spec on new files.
Figures are computed by code. A language model writes the commentary, and every number it
cites is checked against those figures.

![Three input files go through spec.yaml and become both a PowerPoint slide and a Markdown report; next month, new files go through the same spec](docs/overview.png)

## How it works

Rosetta works in two steps. You run `learn` once on a few past reports to get a spec, then
`apply` every time new files arrive to build the next report from that spec.

### The spec

The spec is a YAML file you can read and edit by hand. It has three parts:

- `inputs` lists the files expected: a role, a file pattern and, for tables, the columns and
  their types.
- `metrics` defines the figures, as declarative queries (filter, group, aggregate, sort) or as
  formulas over other figures. A filter like `@latest` picks the most recent period, so the
  same query still works on the next files.
- `output` lists the pages and their slots. A slot holds a value, a table, a chart, an image,
  a fixed text, or a text the model writes from the figures and documents it is given.

```yaml
name: Sales review
inputs:
  - role: sales
    kind: table
    file_pattern: sales_*.xlsx
    columns:
      - {name: month, dtype: date}
      - {name: region, dtype: string}
      - {name: revenue, dtype: float}
  - role: board_memo
    kind: document
    file_pattern: board_memo*.docx
metrics:
  - name: revenue_latest
    query:
      table: sales
      filters: [{column: month, op: eq, value: "@latest"}]
      aggregations: [{column: revenue, function: sum}]
  - name: revenue_previous
    query:
      table: sales
      filters: [{column: month, op: eq, value: "@previous"}]
      aggregations: [{column: revenue, function: sum}]
  - name: revenue_change
    formula: {expression: (revenue_latest - revenue_previous) / revenue_previous}
    format: percent_signed
output:
  format: pptx
  template: november.pptx
  pages:
    - title: Overview
      slots:
        - {id: kpi_revenue, kind: value, metric: revenue_latest, target: "shape:KPI 1"}
        - id: commentary
          kind: text
          target: "shape:Commentary"
          instructions: Comment on the change in revenue, citing the board memo.
          metrics: [revenue_latest, revenue_change]
          inputs: [board_memo]
          max_chars: 300
```

### Learn: from past reports to a spec

`learn` takes pairs of inputs and the report made from them. With two pairs or more it can see
what changes from one report to the next and what stays the same.

1. It reads the input files and splits each report into blocks.
2. For each number shown, it looks for the query that produces it. Common figures are tried
   first (totals, the same per period, changes between periods, figures by group), then an
   agent with read-only table tools searches for the rest. A query is kept only if it gives
   the right number in every example.
3. A text that is the same in every report stays fixed. A text that changes becomes a slot for
   the model. In Markdown reports, paragraphs are paired across examples by their wording, so
   an added paragraph does not shift the others. A number the text cites but no block shows
   is traced to a query proposed by the model and checked by code on every example; a text
   whose numbers nothing in the inputs gives is left out and reported.
4. The model writes instructions for each text slot, so the text can be written again on new
   data.
5. The spec is replayed on the examples without a model, and `learn` reports how many blocks
   it rebuilds exactly.

### Apply: from new files to a new report

![Compute the figures with code, write the text with the model and check its numbers, then build the report. A text with an unknown number is rewritten once.](docs/pipeline.png)

Each new file is matched to its role and its columns are checked before any figure is
computed. Only the middle step calls a model. Each text is then checked: a number passes only
if it appears in the figures or documents the model was given, and the text must fit the
slot's length limit. A text that fails gets one rewrite with the problems listed. If it still
fails, the report is written anyway and `apply` exits with code 2 so you know which texts to
review.

`render` skips the model and leaves a marker in each text slot, which is enough to check the
layout and the figures.

The workflows are LangGraph state graphs over LangChain chat models, so any provider that
`init_chat_model` supports will work.

## Supported formats

| Used as | Formats | What Rosetta does with them |
| ------- | ------- | --------------------------- |
| Data | CSV, Excel | Reads them as tables and computes every figure from them |
| Context | PDF, Word, PowerPoint, Markdown, text, images | Gives them to the model when it writes a text; images can also be placed in the report |
| Past reports, for `learn` | Markdown, PowerPoint | Reads them block by block to learn the spec |
| New reports, from `apply` | Markdown, PowerPoint | Builds them from scratch, or fills the reference deck for PowerPoint |

Word and Excel reports are planned, as is reading the structure of documents and not only their
text.

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra anthropic
cp .env.example .env
```

## Usage

```bash
rosetta inspect inputs/                                 # profile tables, documents and images
rosetta outline review.pptx                             # list the blocks of a finished document
rosetta learn nov/ nov.pptx dec/ dec.pptx -o spec.yaml  # learn a spec from examples
rosetta check spec.yaml inputs/                         # validate inputs and compute the figures
rosetta render spec.yaml inputs/ -o review.pptx         # build the output without calling a model
rosetta apply spec.yaml inputs/ -o review.pptx          # same, with the text slots written by the model
```

`--format markdown` renders the same spec to another format. Exit code 2 means the file was
written but needs a look: for `learn`, some blocks were not learned or not rebuilt exactly; for
`apply`, some texts still fail the check.

```text
$ rosetta inspect december/
sales_2026_12/Sales  (sales_2026_12.xlsx, 8 rows)
  month    date     8 values, 4 distinct, 2026-09-01 to 2026-12-01
  region   string   8 values, 2 distinct, e.g. North, South
  product  string   8 values, 3 distinct, e.g. Laptop, Phone, Tablet
  units    integer  8 values, 8 distinct, 3 to 12
  revenue  float    8 values, 8 distinct, 2400.0 to 14406.0

board_memo_v3  (board_memo_v3.docx, 1 page, 58 characters)
  A new laptop contract was signed in the North in December.

market_note  (market_note.pdf, 1 page, 57 characters)
  Market note Demand for laptops stays strong in the North.

revenue_chart  (revenue_chart.png, image/png, 640x360, 6786 bytes)
```

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

## License

MIT

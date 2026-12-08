# Travel Agent + Arize Phoenix: tracing and evaluation

A LangGraph travel assistant (GPT-4o + tools, served by FastAPI), instrumented with
[Arize Phoenix](https://arize.com/docs/phoenix) through OpenTelemetry/OpenInference, and evaluated
with an LLM-as-a-judge **user frustration** eval.

Built on the baseline repo [trevorlaviale/se-interview](https://github.com/trevorlaviale/se-interview)
for the Arize AI technical assessment. The assessment steps map to this repo as follows:

| Assessment step | Where |
| --- | --- |
| 1. Run the existing application | [Setup](#setup), [Run the agent](#run-the-agent) |
| 2. Extend the agent with a tool | [`tools.py`](tools.py), [Design decisions](#design-decisions-the-weather-tool) |
| 3. Instrument with Phoenix | [`tracing.py`](tracing.py), [Observability](#observability-with-phoenix) |
| 4. Run 10+ queries, export spans | [`scripts/run_queries.py`](scripts/run_queries.py), [`scripts/export_spans.py`](scripts/export_spans.py) |
| 5. User frustration eval and dataset | [`scripts/eval_frustration.py`](scripts/eval_frustration.py), [Evaluation](#evaluation-user-frustration) |

---

## Architecture

```
 user ──POST /chat──► FastAPI (api.py) ──► LangGraph agent (agent.py)
                                              │
                    ┌─────────────────────────┴───────────────────────────┐
                    │  START → llm_call ──tool calls?──► tool_node ──┐     │
                    │             ▲                                 │     │
                    │             └─────────────────────────────────┘     │
                    │          llm_call ──no tool calls──► END            │
                    └──────────────────────────────────────────────────────┘
   llm_call : GPT-4o (temperature 0) bound to the tools below; decides to answer or call tools
   tool_node: runs every tool the LLM requested; the LLM can request several in one turn
              (parallel tool calling), which tool_node then executes one after another

   Tools:
   - duckduckgo_search     web search (baseline)
   - get_weather_forecast  daily forecast for a city, up to 16 days (added, Open-Meteo, no API key)

   Every step is traced ──OTLP/HTTP──► Phoenix (localhost:6006), project "travel-agent"
```

The LLM never runs a tool itself: it returns a tool call (name and arguments), `tool_node` executes it
and feeds the result back, and the loop repeats until the LLM answers without calling a tool.

### Project structure

```
├── agent.py                  # LangGraph agent: graph, system prompt, tool execution
├── tools.py                  # get_weather_forecast tool (Pydantic input/output schemas)
├── tracing.py                # Phoenix / OpenTelemetry / OpenInference setup
├── api.py                    # FastAPI server (/chat, /health); enables tracing at startup
├── scripts/
│   ├── queries.json          # 17 demo queries (happy paths, edge cases, frustrated users)
│   ├── run_queries.py        # sends the queries to the API (step 4)
│   ├── export_spans.py       # exports spans from Phoenix to data/ (step 4)
│   ├── eval_frustration.py   # user frustration LLM-as-a-judge eval (step 5)
│   └── inspect_run.py        # prints one run's message history (debugging without Phoenix)
├── data/
│   ├── spans_travel-agent.{parquet,csv}   # exported spans
│   ├── query_results.json                 # the agent's responses to the demo queries
│   ├── frustration_labels.json            # reviewed reference labels used to check the judge
│   ├── frustration_eval_results.csv       # judge verdicts, explanations, reference labels
│   └── frustrated_interactions_dataset.json  # the Phoenix dataset, exported with the PX CLI
└── .agents/skills, .claude/skills          # Phoenix agent skills (installed with the PX CLI;
                                            #   vendored from Arize-ai/phoenix, Apache-2.0)
```

---

## Setup

### Prerequisites

- Python 3.11–3.14
- [Poetry](https://python-poetry.org/docs/#installation) (`brew install poetry`)
- [pipx](https://pipx.pypa.io) to install the Phoenix server on its own (`brew install pipx`)
- An OpenAI API key
- Optional: Node.js, for the PX CLI and Phoenix agent skills

### 1. Install the app

```bash
poetry install
cp .env.example .env    # then set OPENAI_API_KEY in .env
```

### 2. Install and start Phoenix

The Phoenix **server** is installed separately from the app. The app only needs the lightweight
client libraries that send traces, and the server's FastAPI version conflicts with the app's.

```bash
pipx install arize-phoenix    # tested with arize-phoenix 22.1.0
phoenix serve
```

Phoenix UI: <http://localhost:6006>. Data is stored in `~/.phoenix/phoenix.db` and survives restarts.

> If port 4317 (the standard OpenTelemetry gRPC port) is already used by another collector, such as a
> local Jaeger, start Phoenix with `PHOENIX_GRPC_PORT=4319 phoenix serve`. The app sends traces over
> HTTP on port 6006, so this changes nothing for it.

### 3. Optional: PX CLI and Phoenix skills

```bash
npx @arizeai/phoenix-cli setup skills
```

This installs Arize's agent skills into `.agents/skills` (linked into `.claude/skills`). They are vendored
from [Arize-ai/phoenix](https://github.com/Arize-ai/phoenix) under the Apache-2.0 license. They were used to
build the evaluation against the current `arize-phoenix-evals` 3.x API: the older docs describe
`llm_classify` and `USER_FRUSTRATION_PROMPT_TEMPLATE`, a 1.x API that no longer exists.

The PX CLI was also used to read data back out of Phoenix, for example:

```bash
export PHOENIX_ENDPOINT=http://localhost:6006
npx @arizeai/phoenix-cli dataset list
npx @arizeai/phoenix-cli dataset get frustrated-interactions --format json \
  --file data/frustrated_interactions_dataset.json
```

---

## Run the agent

```bash
poetry run uvicorn api:app --reload --port 8000
```

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What should I pack for Lisbon this weekend?"}'
```

`GET /health` returns `{"status": "ok"}`. Every `/chat` request appears as a trace in Phoenix under the
**travel-agent** project.

---

## Observability with Phoenix

### How it's instrumented

[`tracing.py`](tracing.py) is called once at startup in `api.py`, before the agent is built.
`agent.py` is unchanged by instrumentation:

```python
tracer_provider = register(project_name="travel-agent",
                           endpoint="http://localhost:6006/v1/traces", batch=True)
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
```

- **OpenTelemetry** (`register`): the vendor-neutral standard for producing and shipping traces. It sets
  up a tracer provider and an OTLP/HTTP exporter to Phoenix. `batch=True` exports in the background.
- **OpenInference** (`LangChainInstrumentor`): Arize's open semantic conventions on top of OTel for AI
  workloads. It hooks LangChain/LangGraph so every graph node, LLM call and tool call becomes a span
  with standard attributes (`llm.input_messages`, `llm.token_count.prompt`, `llm.tools`, `tool.name`,
  `input.value`, `output.value`, and so on) and a span kind (`CHAIN`, `LLM`, `TOOL`, ...). The project
  name travels as the OpenInference resource attribute `openinference.project.name`.
- The endpoint is **explicit** on purpose. `register()`'s default is gRPC on `localhost:4317`, which any
  other OTel collector on the machine may own, silently swallowing the traces.

Environment overrides, used by the app and all scripts: `PHOENIX_PROJECT_NAME` and
`PHOENIX_COLLECTOR_ENDPOINT` (the Phoenix base URL, with or without `/v1/traces`).

### Traces vs spans

- A **trace** is one end-to-end request: one `/chat` call.
- A **span** is one unit of work inside it, and spans nest into a tree. For "3 days in Barcelona,
  weather and sights?":

```
LangGraph                       (root span = the trace, CHAIN)
├── llm_call → ChatOpenAI       (LLM: requests both tools in one turn)
├── tool_node
│   ├── get_weather_forecast    (TOOL: {"city": "Barcelona", "days": 3} → structured JSON)
│   └── duckduckgo_search       (TOOL: {"query": "top attractions in Barcelona"} → text)
└── llm_call → ChatOpenAI       (LLM: writes the final answer)
```

### Generate traffic and export spans (step 4)

```bash
poetry run python scripts/run_queries.py              # 17 queries → 17 traces, data/query_results.json
poetry run python scripts/export_spans.py             # → data/spans_travel-agent.{parquet,csv}

# or replay a single category (results go to data/query_results_<category>.json)
poetry run python scripts/run_queries.py --only frustrated
```

The queries in [`scripts/queries.json`](scripts/queries.json) are designed, not random: happy paths
(weather, attractions, mixed, no tool), edge cases (ambiguous city, beyond the forecast window,
misspelling), capability gaps (booking flights and hotels), and frustrated users, so that the traces
and the eval have real failures to surface.

### Debugging insights found in the traces

All 17 requests returned HTTP 200. The traces showed problems that no error monitor would flag:

| Finding | How it shows up in Phoenix |
| --- | --- |
| **Stale dates.** The system prompt doesn't give today's date, so the model guesses its training year | Tool span input `{'query': 'events in Lisbon November 2023'}`. Find every instance with the span filter `span_kind == 'TOOL' and '2023' in input.value` |
| **Wrong and inconsistent weekdays** (same root cause). The model invents weekdays for the tool's dates: Dec 7, 2026 (a Monday) is "Friday" in the Lisbon answer and "Saturday" in the Berlin answer; Seattle calls Dec 6 (a Sunday) "Saturday" | Final LLM output of the Lisbon "this weekend", Berlin and Seattle traces |
| **Skipped tool and wrong logic.** "Bali in 3 weeks" never calls the weather tool and offers a forecast for "the first part of your trip", which cannot exist. Likely trigger: the tool description says to cover the first 16 days of a trip that *extends* beyond 16 days, but doesn't cover a trip that *starts* after day 16 | Trace with a single LLM span and no tool span |
| **Provider latency.** One request took 34s, of which 31.8s was a single OpenAI call, not our code | Span filter `latency_ms > 10000` |
| **Capability gaps.** Booking requests are deflected to Expedia or KAYAK | LLM output; caught by the frustration eval |

The date bug is left in on purpose: it's a live demo of finding a bug in a trace and testing the fix in
the Phoenix Prompt Playground (span → ▷ Prompt Playground → add today's date to the system prompt → Run).

---

## Design decisions: the weather tool

`get_weather_forecast(city, days)` returns a real daily forecast from the free
[Open-Meteo](https://open-meteo.com) API (geocoding, then forecast). No API key is needed.

| Decision | Rationale |
| --- | --- |
| A weather tool | A core travel question, with real data instead of mocks, and a clear routing boundary against web search (weather questions go to weather, sights to search) |
| Input is `days` from today (1–16), not calendar dates | The LLM doesn't know today's date (see the stale-date finding), so asking for dates would invite past or invented ones; `days` always starts from the real today. It doesn't fully solve the problem: the model still has to turn "this weekend" or "next week" into a day count and name the weekdays, and the traces show it gets that wrong without today's date. 16 is Open-Meteo's forecast horizon |
| Pydantic **input** schema | Becomes the JSON schema the LLM sees, including descriptions and bounds, and rejects invalid arguments |
| Pydantic **output** schema (`WeatherForecastResult`) | Guaranteed, documented structured output: `status`, `city`, `region`, `country`, `timezone`, `days[]` (`date`, `summary`, temperatures, rain probability and amount). The LLM, Phoenix and evals all see the same JSON |
| Errors come back as data (`status: "error"`), not exceptions | The agent can explain the problem ("couldn't find that city") instead of the request crashing. `tool_node` also catches invalid LLM arguments and returns them as an error message |
| The tool description states when, and when not, to use it | The description is the routing prompt ("Use for weather… Do NOT use web search for weather forecasts"). The system prompt was updated to match |
| Careful place resolution | An independent review found the first version picked the geocoder's first hit: "Bali" became a town in India and "Paris, Texas" became Paris, France, all with `status: ok`. The tool now fetches 10 candidates, filters to populated places, matches the country or state qualifier (including US state abbreviations), prefers exact name matches (`St`/`St.`/`Saint`, accents ignored), picks the most populous, returns `region` so the match can be checked, and adds a `warning` when the qualifier can't be matched |
| `raise_for_status()` on both HTTP calls | A rate limit (429) must not be reported as "city not found" |

Verified routing: weather → weather tool; museums → search; "weather and sights" → both tools
requested in one turn; "capital of Japan" → no tool.

---

## Evaluation: user frustration

```bash
poetry run python scripts/eval_frustration.py
```

### Methodology

1. **Level.** Frustration is a per-request judgment, so the eval reads each trace's **root span**
   (`parent_id is None`) and annotates that span. Scoring every span would multiply the counts.
2. **Inputs.** The judge receives the user's message, the agent's final answer, and the **request date**
   taken from the trace timestamp. Without the date, the judge can't tell that "November 2023" is the
   wrong answer to "this month". Phoenix stores timestamps in UTC, so the request date is the UTC date.
   That can be a day ahead of the user's local date (here: Monday in UTC for questions asked on a
   Sunday evening, US Pacific time).
3. **Judge.** `ClassificationEvaluator` from `arize-phoenix-evals` 3.x with GPT-4o, two labels
   (`frustrated` = 1.0, `not_frustrated` = 0.0, `direction="minimize"`) and an explanation for each
   verdict.
4. **Rubric.** Adapted from Phoenix's pre-built `UserFrictionEvaluator` signals (frustration, retry,
   correction). That evaluator was not usable as-is: its rubric labels a first user message with no
   preceding assistant turn as `no_friction`, and every message in this single-turn agent is a first
   message, so by its own rule it would label every trace "no friction". The custom rubric labels
   `frustrated` when:
   - **Expressed:** the message shows annoyance or impatience, refers to earlier failed attempts, or
     shouts, **or**
   - **Unmet need:** the answer only deflects to other websites, is generic when specifics were asked,
     covers the wrong time period, place or thing, or ends in an offer instead of answering.

   Edge cases are decided in the prompt. An honest limitation counts as not frustrated only if it still
   gives specific, useful information. Expressed frustration counts even when the answer is good.
   Unverifiable facts (prices, forecasts) are not judged. Ambiguous cases go to `not_frustrated`, which
   favours precision so the frustrated dataset stays clean.
5. **Logging.** Verdicts are logged with `log_span_annotations_dataframe` as annotation
   `user_frustration` (annotator kind LLM, metadata `evaluator_version` and `judge_model`). The judge's
   own runs are traced to a separate project, **travel-agent-evals**.

### Results (24 traces)

The eval scores every root span in the `travel-agent` project. When it ran, the project held
**24 traces**: the 17 demo queries from `scripts/queries.json`, plus 7 earlier development runs (manual
`curl` calls and `scripts/inspect_run.py`, including two repeats of demo questions). Running the
documented steps on a fresh Phoenix gives 17 traces, so counts will differ slightly.

- Scored 24, failed 0. **7 frustrated (29%)**: 4 expressed frustration, and 3 unmet needs (flight
  booking, Tokyo hotel, Lisbon events "November 2023").
- **The judge was checked against reference labels** ([`data/frustration_labels.json`](data/frustration_labels.json)).
  They were drafted with AI assistance from each question and the actual answer before the judge ran,
  then reviewed and approved by the author. The judge never sees them; the script compares them with
  the judge's verdicts afterwards, in code. Labels are keyed by question text: the 21 labels cover 23
  of the 24 traces (two questions were asked twice and share a label; one development variant,
  "Barcelona … next week", is unlabelled and left out of the comparison).

| Metric | Value |
| --- | --- |
| Agreement | 22 / 23 (96%) |
| Precision on `frustrated` | 7 / 7 |
| Recall on `frustrated` | 7 / 8 |

- **The miss:** "Bali in 3 weeks". The judge accepted "I can provide the forecast for the first part of
  your trip" without working out that a trip starting in 3 weeks lies entirely beyond the 16-day
  forecast. This is a reasoning miss. The prompt was deliberately **not** patched for this one record,
  to avoid overfitting. Candidate general fixes: give the judge the tool results as evidence, or test a
  stronger judge model.
- Frustration is not correctness. The Seattle and Lisbon "this weekend" answers mislabel weekdays,
  and the Barcelona "next week" answer covers this week. Both the reference labels and the judge call
  them `not_frustrated`, because the answers look helpful and a user may not notice. That is a
  correctness failure, and it needs its own eval (see next steps) rather than a broader frustration
  rubric.

### Dataset of frustrated interactions

Created in the Phoenix UI from the filtered spans:

1. **travel-agent** project → **Spans** tab, filter `annotations['user_frustration'].label == 'frustrated'`
2. Select all (7 spans) → **Add to Dataset** → **+** → name `frustrated-interactions` → **Create and add**

Each of the 7 examples keeps the input messages, the output, the judge's label and explanation in its
metadata, and a link back to its source span. The dataset lives in Phoenix (**Datasets & Experiments**),
is versioned, and is ready for an experiment that tests a fix against it. A copy exported with the PX CLI
is in [`data/frustrated_interactions_dataset.json`](data/frustrated_interactions_dataset.json), so it can
be read without a Phoenix instance.

---

## Known limitations and next steps

- **Fix the date bug and prove it:** add today's date to the system prompt, run a Phoenix **experiment**
  over `frustrated-interactions`, and compare frustration before and after.
- **Multi-turn conversations:** the agent is single-turn. Adding conversation memory and
  `session.id` would enable Phoenix **Sessions** and the pre-built `UserFrictionEvaluator`.
- **More evals:** a correctness eval (dates, weekdays), plus Phoenix's pre-built `ToolSelectionEvaluator`
  and `ToolResponseHandlingEvaluator` for the agent's tool use.
- **Judge alignment:** grow the reference set with labels from domain reviewers, store them in Phoenix
  as human annotations next to the judge's, and iterate on the judge (see the
  `phoenix-judge-alignment` skill).
- `days=1` returns the forecast for today in the city's timezone. "Tomorrow" questions are only right
  when the timezone difference happens to make it so.

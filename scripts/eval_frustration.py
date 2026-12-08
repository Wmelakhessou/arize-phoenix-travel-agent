"""User frustration eval (assignment step 5).

LLM-as-a-judge over every trace in the travel-agent project:
  1. Read each trace's ROOT span from Phoenix (one row per user request).
  2. Extract the user's message and the agent's final answer.
  3. Ask a judge LLM: "frustrated" or "not_frustrated", with an explanation.
  4. Log the verdicts back onto the root spans as annotations named "user_frustration".
  5. Compare the judge with our own reference labels (data/frustration_labels.json).

The judge's own runs are traced to a separate Phoenix project, travel-agent-evals: the evals
library emits an EVALUATOR span per record with the judge's LLM call inside it, so you can
inspect exactly what the judge saw and answered.

Usage:
    poetry run python scripts/eval_frustration.py
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # make tracing.py importable from scripts/

import pandas as pd  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from phoenix.client import Client  # noqa: E402
from phoenix.client.types.spans import SpanQuery  # noqa: E402
from phoenix.evals import LLM, ClassificationEvaluator, evaluate_dataframe  # noqa: E402
from phoenix.evals.utils import to_annotation_dataframe  # noqa: E402
from phoenix.otel import register  # noqa: E402

from tracing import phoenix_base_url  # noqa: E402

load_dotenv(ROOT / ".env")

APP_PROJECT = os.getenv("PHOENIX_PROJECT_NAME", "travel-agent")
EVAL_PROJECT = f"{APP_PROJECT}-evals"
PHOENIX_URL = phoenix_base_url()
JUDGE_MODEL = "gpt-4o"
EVAL_NAME = "user_frustration"
EVAL_VERSION = "v1"

# The rubric: one sentence of task, inputs in tags, a definition per label, edge cases decided.
# Adapted from Phoenix's pre-built UserFrictionEvaluator signals (frustration, retry, correction),
# rewritten for a single-turn agent where there is no earlier assistant turn to react to.
FRUSTRATION_TEMPLATE = """You are checking whether the user of a travel assistant is, or will be left, frustrated by one interaction.

<request_date>{{request_date}}</request_date>
<user_message>{{{user_message}}}</user_message>
<assistant_response>{{{assistant_response}}}</assistant_response>

"frustrated": at least one of these holds.
- Expressed frustration: the user's message shows annoyance, impatience or disappointment, refers to earlier failed attempts or answers (for example "I've asked three times", "your last answer was useless"), or shouts (all caps, repeated exclamation marks).
- Unmet need: the response leaves the core of the request unmet in a way a reasonable user would find frustrating. That means it only points the user to other websites or services instead of giving the specific information asked for; or it answers with generic information when the user asked for specifics; or it gives information that is clearly about the wrong time period, place or thing (use the request date to judge time periods); or it ends in an offer or question instead of answering a request it could have answered.

"not_frustrated": the user's message is neutral or positive, and the response directly addresses the core request with specific, relevant information.

Edge cases:
- An honest limitation ("I can't book flights") is "not_frustrated" only if the response still gives specific, useful information toward the user's goal. A limitation followed only by links or website names is "frustrated".
- Expressed frustration makes the record "frustrated" even when the response is good, because the user arrived frustrated.
- Do not judge facts you cannot verify from the text, such as prices, opening hours or forecasts.
- When the evidence is ambiguous, choose "not_frustrated".

In your explanation, first name the signal ("expressed", "unmet need" or "none"), then justify it in one or two sentences."""


def message_text(json_value: str, position: int) -> str:
    """LangGraph root spans store {"messages": [...]} as JSON; pull one message's text."""
    messages = json.loads(json_value)["messages"]
    return messages[position]["data"]["content"]


def main() -> None:
    # The evals library traces its own runs to the registered tracer: keep them out of the app's project.
    tracer_provider = register(project_name=EVAL_PROJECT, endpoint=f"{PHOENIX_URL}/v1/traces", batch=True)

    client = Client(base_url=PHOENIX_URL)

    # 1. Root spans only = one row per trace (per user request). Limit set above the project size.
    roots = client.spans.get_spans_dataframe(
        project_identifier=APP_PROJECT,
        query=SpanQuery().where("parent_id is None"),
        limit=10_000,
        timeout=60,
    )
    print(f"Read {len(roots)} root spans (traces) from project '{APP_PROJECT}'")
    # A request that errored has no final answer to judge: skip it and say how many were skipped.
    no_output = roots["attributes.output.value"].isna()
    if no_output.any():
        print(f"Skipping {no_output.sum()} traces with no output (the app errored)")
        roots = roots[~no_output]
    if roots.empty:
        sys.exit("Nothing to score.")

    # 2. Build the judge's inputs, keeping the span id index so verdicts go back onto the right span.
    # request_date is the trace's start time in UTC (Phoenix stores timestamps in UTC).
    eval_df = pd.DataFrame(
        {
            "user_message": roots["attributes.input.value"].apply(lambda v: message_text(v, 0)),
            "assistant_response": roots["attributes.output.value"].apply(lambda v: message_text(v, -1)),
            "request_date": roots["start_time"].dt.strftime("%A %Y-%m-%d"),
        },
        index=roots.index,
    )

    judge = ClassificationEvaluator(
        name=EVAL_NAME,
        llm=LLM(provider="openai", model=JUDGE_MODEL),
        prompt_template=FRUSTRATION_TEMPLATE,
        choices={"frustrated": 1.0, "not_frustrated": 0.0},
        direction="minimize",  # score 1.0 = the bad outcome (frustrated)
    )

    # Print exactly what the judge will see for one record before running the batch.
    sample = eval_df.iloc[0].to_dict()
    print("\n--- Rendered judge prompt (first record) ---")
    print(judge.prompt_template.render(variables=sample)[:1500])
    print("--- end ---\n")

    # 3. Run the judge on every record (errors are kept as failed rows, not raised).
    results = evaluate_dataframe(dataframe=eval_df, evaluators=[judge], exit_on_error=False)
    status = results[f"{EVAL_NAME}_execution_details"].apply(lambda d: d.get("status"))
    succeeded = status.isin(["COMPLETED", "COMPLETED WITH RETRIES"])
    print(f"Judge scored {succeeded.sum()} records, failed on {(~succeeded).sum()}")

    # 4. Log verdicts onto the root spans as annotations (only successfully scored rows).
    annotations = to_annotation_dataframe(dataframe=results[succeeded])
    annotations["metadata"] = [{"evaluator_version": EVAL_VERSION, "judge_model": JUDGE_MODEL}] * len(annotations)
    client.spans.log_span_annotations_dataframe(dataframe=annotations, sync=True)
    print(f"Logged {len(annotations)} '{EVAL_NAME}' annotations to Phoenix\n")

    scored = results[succeeded].copy()
    scored["judge_label"] = scored[f"{EVAL_NAME}_score"].apply(lambda s: s["label"])
    scored["judge_explanation"] = scored[f"{EVAL_NAME}_score"].apply(lambda s: s.get("explanation", ""))
    for _, row in scored.sort_values("judge_label").iterrows():
        print(f"[{row['judge_label']:>14}] {row['user_message'][:70]}")
    n_frustrated = (scored["judge_label"] == "frustrated").sum()
    if len(scored):
        print(f"\nFrustrated: {n_frustrated} of {len(scored)} traces ({n_frustrated / len(scored):.0%})")

    # 5. Check the judge against our reference labels (evaluating the evaluator).
    # Labels are keyed by question text, so a question asked twice shares one label.
    reference = json.loads((ROOT / "data" / "frustration_labels.json").read_text())["labels"]
    scored["reference_label"] = scored["user_message"].map(lambda q: reference.get(q, {}).get("label"))
    out = ROOT / "data" / "frustration_eval_results.csv"
    scored[["user_message", "assistant_response", "request_date", "judge_label", "judge_explanation", "reference_label"]].to_csv(out)
    print(f"\nSaved results to {out.relative_to(ROOT)}")

    compared = scored[scored["reference_label"].notna()]
    if compared.empty:
        print("No traces match the reference labels; skipping the judge check.")
    else:
        agree = (compared["judge_label"] == compared["reference_label"]).sum()
        tp = ((compared["judge_label"] == "frustrated") & (compared["reference_label"] == "frustrated")).sum()
        fp = ((compared["judge_label"] == "frustrated") & (compared["reference_label"] == "not_frustrated")).sum()
        fn = ((compared["judge_label"] == "not_frustrated") & (compared["reference_label"] == "frustrated")).sum()
        print(f"\n--- Judge vs reference labels ({len(compared)} labelled records) ---")
        print(f"Agreement: {agree}/{len(compared)} ({agree / len(compared):.0%})")
        print(f"Precision on 'frustrated': {tp}/{tp + fp}   Recall on 'frustrated': {tp}/{tp + fn}")
        for _, row in compared[compared["judge_label"] != compared["reference_label"]].iterrows():
            print(f"\nDISAGREE  judge={row['judge_label']}  reference={row['reference_label']}")
            print(f"  Q: {row['user_message'][:100]}")
            print(f"  Judge: {row['judge_explanation'][:300]}")

    tracer_provider.force_flush()  # make sure the judge's spans reach Phoenix before exiting


if __name__ == "__main__":
    main()

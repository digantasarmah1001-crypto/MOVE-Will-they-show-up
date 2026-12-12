import json
import sys
from pathlib import Path

import anthropic
import numpy as np
import pandas as pd
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from thesis.data.datasets import noshow_data
from thesis.data.features import split
from thesis.eval.metrics import bootstrap_diff, evaluate

# Asks an LLM for each visit's chance of attending, as someone pasting the data into a chatbot would.
# Run "submit" once, then "collect" when the batch has ended (usually within an hour).
root = Path(__file__).resolve().parent.parent
state = root / "data/processed/llm_batch.json"
MODEL, N, SHOTS = "claude-opus-5-5", 500, 50
SCHEMA = {"type": "object", "properties": {"probability": {"type": "number"}},
          "required": ["probability"], "additionalProperties": False}

d = noshow_data()
df, y = d["df"], d["y"]
tr, te = (part.index for part in split(df, d["date"], "2016-05-25"))
sample = pd.Series(te).sample(N, random_state=0).values


def describe(r):
    return (f"{'Woman' if r.gender == 'F' else 'Man'}, age {r.age}, neighbourhood {r.neighbourhood.title()}. "
            f"Welfare programme: {'yes' if r.scholarship else 'no'}. Hypertension: {'yes' if r.hypertension else 'no'}, "
            f"diabetes: {'yes' if r.diabetes else 'no'}, alcoholism: {'yes' if r.alcoholism else 'no'}, "
            f"disability: {'yes' if r.handicap else 'no'}. Booked {r.lead_days} days ahead for a "
            f"{r.appointment_day:%A}. SMS reminder: {'yes' if r.sms_received else 'no'}. "
            f"Earlier visits seen: {int(r.prior_visits)}, of which missed: {int(r.prior_no_shows)}.")


TASK = ("A patient has an appointment at a public health clinic in Vitória, Brazil, in 2016.\n\n{}\n\n"
        "What is the probability that this patient attends the appointment? Give a number between 0 and 1.")
shots = pd.Series(tr).sample(SHOTS, random_state=1).values
CONTEXT = ("You predict whether patients attend clinic appointments. In this clinic system, "
           f"{y[tr].mean():.0%} of appointments were attended. Here are {SHOTS} past appointments and what happened:\n\n"
           + "\n".join(f"- {describe(df.loc[i])} Outcome: {'attended' if y[i] else 'missed'}." for i in shots))
PROMPTS = {"plain": None, "with context": CONTEXT}


def params(system, row):
    p = dict(model=MODEL, max_tokens=8000, output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
             messages=[{"role": "user", "content": TASK.format(describe(row))}])
    if system:
        p["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    return MessageCreateParamsNonStreaming(**p)


client = anthropic.Anthropic()
if sys.argv[1:] == ["submit"]:
    requests = [Request(custom_id=f"{k}-{i}", params=params(system, df.loc[i]))
                for k, (name, system) in enumerate(PROMPTS.items()) for i in sample]
    batch = client.messages.batches.create(requests=requests)
    state.write_text(json.dumps({"id": batch.id}))
    print("submitted", batch.id, len(requests), "requests")
    sys.exit()

batch = client.messages.batches.retrieve(json.loads(state.read_text())["id"])
if batch.processing_status != "ended":
    sys.exit(f"batch still {batch.processing_status}: {batch.request_counts}")
answers = {}
for r in client.messages.batches.results(batch.id):
    if r.result.type == "succeeded" and r.result.message.stop_reason == "end_turn":
        text = next(b.text for b in r.result.message.content if b.type == "text")
        answers[r.custom_id] = json.loads(text)["probability"]
preds = pd.read_parquet(root / "data/processed/preds_noshow_all.parquet").loc[sample]
for k, name in enumerate(PROMPTS):
    preds[f"LLM, {name}"] = [answers.get(f"{k}-{i}", np.nan) for i in sample]
preds.to_parquet(root / "data/processed/preds_llm.parquet")

ok = preds.notna().all(axis=1).values
yt, who = y[sample].values[ok], d["people"][sample].values[ok]
rows = []
for model in preds:
    p = preds[model].values[ok].clip(0.001, 0.999)
    diff = bootstrap_diff(yt, p, preds["hierarchical Bayes, online"].values[ok], who)
    rows.append({"model": model, "n": ok.sum(), **evaluate(yt, p), "distinct_values": len(np.unique(p)),
                 "vs_bayes": diff[0], "vs_bayes_ci": f"{diff[1]:.3f} to {diff[2]:.3f}"})
out = pd.DataFrame(rows)
out.to_csv(root / "results/tables/llm_comparison.csv", index=False)
print(f"{len(answers)} of {2 * N} answers usable, usage: {batch.request_counts}")
print(out.round(3).to_string(index=False))

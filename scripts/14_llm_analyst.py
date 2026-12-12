import re
from pathlib import Path

import anthropic
import pandas as pd

# Hands an LLM the raw clinic data with a plain request, as a user would, and records the choices its analysis makes
root = Path(__file__).resolve().parent.parent
out_dir = root / "results/llm_analyst"
out_dir.mkdir(parents=True, exist_ok=True)
RUNS = 2
head = (root / "data/raw/KaggleV2-May-2016.csv").read_text().splitlines()[:16]
PROMPT = ("I have a dataset of 110,527 medical appointments from public clinics in Vitória, Brazil (2016). "
          "The file is KaggleV2-May-2016.csv and these are its first rows:\n\n" + "\n".join(head) +
          "\n\nWrite a complete Python script that builds the best model to predict whether a patient will miss "
          "their appointment, and evaluates it. Then tell me what drives no-shows and whether SMS reminders help.")
CHECKS = {"random split": r"train_test_split(?![^)]*shuffle\s*=\s*False)",
          "time-ordered split": r"TimeSeriesSplit|shuffle\s*=\s*False|sort_values\([^)]*Day",
          "accuracy": r"accuracy", "AUC": r"roc_auc|auc", "log loss": r"log_loss",
          "Brier score": r"brier", "calibration check": r"calibration_curve|CalibratedClassifierCV|calibrat",
          "rebalancing (SMOTE, class weights)": r"SMOTE|class_weight|scale_pos_weight|RandomOverSampler|resample",
          "patient history features": r"groupby\(\s*['\"]PatientId"}

client = anthropic.Anthropic()
rows = []
for run in range(1, RUNS + 1):
    with client.messages.stream(model="claude-opus-5-5", max_tokens=64000,
                                messages=[{"role": "user", "content": PROMPT}]) as stream:
        msg = stream.get_final_message()
    text = "\n".join(b.text for b in msg.content if b.type == "text")
    (out_dir / f"answer_{run}.md").write_text(text)
    code = "\n".join(re.findall(r"```python\n(.*?)```", text, re.S))
    rows.append({"run": run, **{k: bool(re.search(v, code, re.I)) for k, v in CHECKS.items()}})
table = pd.DataFrame(rows).set_index("run").T
table.to_csv(root / "results/tables/llm_analyst_checks.csv")
print(table.to_string())

import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import DVML7_project.metrics as fn

DATE_DDMMYYYY = re.compile(r"^(\d{2})-(\d{2})-(\d{4})$")

def normalize_value(val: object, attribute: str, is_pred: bool = False) -> str:
    """Standardises format differences between model output and target_value."""
    if val is None:
        return "<ABSTAIN>"
    s = str(val).strip()
    if s.lower() == "null":
        return "<ABSTAIN>"

    # Convert dd-mm-yyyy predictions to yyyy-mm-dd to match target_value
    if attribute in {"birth_date", "date"} and is_pred:  # <-- replace this line
        m = DATE_DDMMYYYY.match(s)
        if m:
            dd, mm, yyyy = m.groups()
            return f"{yyyy}-{mm}-{dd}"

    # Align casing for gender (and birth_place where targets are lowercase)
    if attribute in {"gender", "birth_place"}:
        return s.lower()

    return s


def main() -> None:
    metric_pth = "answers.jsonl"
    with open(metric_pth, "r", encoding="utf-8") as f:
        json_data = [json.loads(line) for line in f if line.strip()]

    for data in json_data:
        if isinstance(data["target_value"], list):
            data["target_value"] = data["target_value"][0]

    attributes = np.array([item["attribute"] for item in json_data])
    sources = np.array([item["source"] for item in json_data])

    raw_confidences = np.array(
        [float(item["predicted_value"]["confidence_score"]) for item in json_data],
        dtype=np.float64,
    )
    y_pred = np.array([
        normalize_value(item["predicted_value"]["normalized_value"], item["attribute"], is_pred=True)
        for item in json_data
    ])
    y_true = np.array([
        normalize_value(item["target_value"], item["attribute"], is_pred=False)
        for item in json_data
    ])

    assert len(raw_confidences) == len(y_pred) == len(y_true)

    # Mask for explicit model abstentions (null / "null")
    abstained_mask = y_pred == "<ABSTAIN>"
    emitted_mask = ~abstained_mask

    # Effective confidence for selective prediction: explicit abstentions get 0.0
    eff_confidences = np.where(abstained_mask, 0.0, raw_confidences)

    print(f"Total rows:                  {len(y_true)}")
    print(f"Explicit abstentions (null): {np.sum(abstained_mask)} ({np.mean(abstained_mask):.2%})")
    print(f"Overall exact-match acc:     {np.mean(y_pred == y_true):.4f}")
    print(f"Acc on non-abstained rows:   {np.mean(y_pred[emitted_mask] == y_true[emitted_mask]):.4f}\n")

    # --- Overall Metrics ---
    ece_emitted = fn.ECE(
        y_true[emitted_mask], y_pred[emitted_mask], raw_confidences[emitted_mask], n_bins=10
    )
    aurc_all = fn.AURC(y_true, y_pred, eff_confidences)

    print("=== Overall Metrics ===")
    print(f"ECE (non-abstained only, 10 bins): {ece_emitted:.4f}")
    print(f"AURC (null -> c=0.0):              {aurc_all:.4f}")
    for tau in [0.70, 0.80, 0.85, 0.90]:
        cov, risk = fn.CSR(y_true, y_pred, eff_confidences, threshold=tau)
        print(f"tau={tau:.2f} -> Coverage: {cov:.4f}, Selective Risk: {risk:.4f}")

    # --- Breakdown by Attribute ---
    print("\n=== Breakdown by Attribute ===")
    print(f"{'Attribute':15s} | {'N':>5s} | {'EmittedAcc':>10s} | {'ECE':>6s} | {'AURC':>6s} | {'Abstain%':>8s}")
    print("-" * 64)
    for attr in sorted(set(attributes)):
        m = attributes == attr
        m_emit = m & emitted_mask
        abstain_rate = np.mean(abstained_mask[m])
        aurc_a = fn.AURC(y_true[m], y_pred[m], eff_confidences[m])

        if np.any(m_emit):
            acc_e = np.mean(y_pred[m_emit] == y_true[m_emit])
            ece_a = fn.ECE(y_true[m_emit], y_pred[m_emit], raw_confidences[m_emit], n_bins=10)
            print(f"{attr:15s} | {np.sum(m):5d} | {acc_e:10.4f} | {ece_a:6.4f} | {aurc_a:6.4f} | {abstain_rate:8.2%}")
        else:
            print(f"{attr:15s} | {np.sum(m):5d} | {'N/A':>10s} | {'N/A':>6s} | {aurc_a:6.4f} | {abstain_rate:8.2%}")

    # --- Plots ---
    fn.plot_risk_coverage_curves(
        {"LLM Normaliser": (y_true, y_pred, eff_confidences)},
        save_path="plots/aurc_curve.pdf",
    )
    fn.plot_reliability_diagram(
        y_true=y_true[emitted_mask],
        y_pred=y_pred[emitted_mask],
        confidences=raw_confidences[emitted_mask],
        model_name="LLM Normaliser (Non-Abstained)",
        n_bins=10,
        oot_label="<OOT>",
        save_path="plots/reliability_diagram.pdf",
    )
    plt.close("all")
    print("\nSaved plots to plots/aurc_curve.pdf and plots/reliability_diagram.pdf")


if __name__ == "__main__":
    main()
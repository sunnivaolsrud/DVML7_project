import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import metrics as fn


def clean_str(val: object, lowercase: bool = False) -> str:
    """Normalises None/'null' predictions and strips whitespace."""
    if val is None:
        return "<ABSTAIN>"
    s = str(val).strip()
    if s.lower() == "null":
        return "<ABSTAIN>"
    return s.lower() if lowercase else s


def main() -> None:
    metric_pth = Path("answers.jsonl")
    with open(metric_pth, "r", encoding="utf-8") as f:
        json_data = [json.loads(line) for line in f if line.strip()]

    for data in json_data:
        if isinstance(data["target_value"], list):
            data["target_value"] = data["target_value"][0]

    # Toggle lowercase=True to ignore casing mismatches like "Wien" vs "wien"
    LOWERCASE = False

    confidences = np.array(
        [float(item["predicted_value"]["confidence_score"]) for item in json_data],
        dtype=np.float64,
    )
    y_pred = np.array(
        [clean_str(item["predicted_value"]["normalized_value"], LOWERCASE) for item in json_data]
    )
    y_true = np.array(
        [clean_str(item["target_value"], LOWERCASE) for item in json_data]
    )
    attributes = np.array([item["attribute"] for item in json_data])
    sources = np.array([item["source"] for item in json_data])

    assert len(confidences) == len(y_pred) == len(y_true)

    # Check whether OOT ground truth exists
    has_oot = np.any(y_true == "<OOT>")

    print(f"Total rows: {len(y_true)}")
    print(f"Raw accuracy (exact match): {np.mean(y_pred == y_true):.4f}")
    print(f"Model explicit abstentions (null/'null'): {np.mean(y_pred == '<ABSTAIN>'):.4f}")
    print(f"Mean confidence: {np.mean(confidences):.4f}\n")

    if has_oot:
        results = fn.evaluate_all(
            y_true=y_true,
            y_pred=y_pred,
            confidences=confidences,
            threshold=0.80,
            oot_label="<OOT>",
            n_bins=10,
        )
        for k, v in results.items():
            print(f"{k:22s}: {v:.4f}")
    else:
        # In-taxonomy only metrics (skip OOT AUROC/AUPR/FPR@95)
        ece = fn.ECE(y_true, y_pred, confidences, n_bins=10)
        aurc = fn.AURC(y_true, y_pred, confidences)
        print("=== Overall Metrics (In-Taxonomy Only; no <OOT> in target_value) ===")
        print(f"ECE (10 bins): {ece:.4f}")
        print(f"AURC:          {aurc:.4f}")
        for tau in [0.70, 0.80, 0.85, 0.90]:
            cov, risk = fn.CSR(y_true, y_pred, confidences, threshold=tau)
            print(f"tau={tau:.2f} -> Coverage: {cov:.4f}, Selective Risk: {risk:.4f}")

    # --- Breakdown by Attribute ---
    print("\n=== Breakdown by Attribute ===")
    print(f"{'Attribute':15s} | {'N':>5s} | {'Acc':>6s} | {'ECE':>6s} | {'AURC':>6s} | {'Abstain%':>8s}")
    print("-" * 60)
    for attr in sorted(set(attributes)):
        mask = attributes == attr
        acc = np.mean(y_pred[mask] == y_true[mask])
        ece_a = fn.ECE(y_true[mask], y_pred[mask], confidences[mask], n_bins=10)
        aurc_a = fn.AURC(y_true[mask], y_pred[mask], confidences[mask])
        abstain_rate = np.mean(y_pred[mask] == "<ABSTAIN>")
        print(f"{attr:15s} | {np.sum(mask):5d} | {acc:6.4f} | {ece_a:6.4f} | {aurc_a:6.4f} | {abstain_rate:8.2%}")

    # --- Breakdown by Source ---
    print("\n=== Breakdown by Source ===")
    print(f"{'Source':15s} | {'N':>5s} | {'Acc':>6s} | {'ECE':>6s} | {'AURC':>6s}")
    print("-" * 48)
    for src in sorted(set(sources)):
        mask = sources == src
        acc = np.mean(y_pred[mask] == y_true[mask])
        ece_s = fn.ECE(y_true[mask], y_pred[mask], confidences[mask], n_bins=10)
        aurc_s = fn.AURC(y_true[mask], y_pred[mask], confidences[mask])
        print(f"{src:15s} | {np.sum(mask):5d} | {acc:6.4f} | {ece_s:6.4f} | {aurc_s:6.4f}")

    # --- Generate Plots ---
    fn.plot_risk_coverage_curves(
        {"LLM Normaliser": (y_true, y_pred, confidences)},
        save_path="plots/aurc_curve.pdf",
    )
    fn.plot_reliability_diagram(
        y_true=y_true,
        y_pred=y_pred,
        confidences=confidences,
        model_name="LLM Normaliser",
        n_bins=10,
        oot_label="<OOT>",
        save_path="plots/reliability_diagram.pdf",
    )
    plt.close("all")
    print("\nSaved plots to plots/aurc_curve.pdf and plots/reliability_diagram.pdf")

    # Ablation: map explicit <ABSTAIN> predictions to confidence = 0.0
    abstain_mask = y_pred == "<ABSTAIN>"
    conf_ablation = np.where(abstain_mask, 0.0, confidences)

    ece_abl = fn.ECE(y_true, y_pred, conf_ablation, n_bins=10)
    aurc_abl = fn.AURC(y_true, y_pred, conf_ablation)

    print("=== Ablation: Explicit Refusals Mapped to c(v) = 0.0 ===")
    print(f"ECE (10 bins): {ece_abl:.4f} (was {ece:.4f})")
    print(f"AURC:          {aurc_abl:.4f} (was {aurc:.4f})")
    for tau in [0.70, 0.80, 0.85, 0.90]:
        cov, risk = fn.CSR(y_true, y_pred, conf_ablation, threshold=tau)
        print(f"tau={tau:.2f} -> Coverage: {cov:.4f}, Selective Risk: {risk:.4f}")

    # Overlay both curves on one plot for Section 4.3 (Ablation)
    fn.plot_risk_coverage_curves(
        {
            "Raw LLM Confidence": (y_true, y_pred, confidences),
            "Refusal-Corrected (c=0 on null)": (y_true, y_pred, conf_ablation),
        },
        save_path="plots/aurc_ablation.pdf",
    )

if __name__ == "__main__":
    main()
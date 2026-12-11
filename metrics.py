from typing import Literal, overload
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


# Expected Calibration Error (ECE)
def ECE(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Computes Expected Calibration Error (ECE) on in-taxonomy predictions."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidences = np.asarray(confidences, dtype=np.float64)

    if not (len(y_true) == len(y_pred) == len(confidences)):
        raise ValueError(
            "y_true, y_pred, and confidences must have the same length."
        )
    if len(y_true) == 0:
        raise ValueError("Input arrays must not be empty.")
    if np.any((confidences < 0.0) | (confidences > 1.0)):
        raise ValueError("All confidence scores must lie in [0, 1].")

    accuracies = (y_pred == y_true).astype(np.float64)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)

    for m in range(n_bins):
        lower, upper = bin_boundaries[m], bin_boundaries[m + 1]
        if m == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)

        bin_count = np.sum(in_bin)
        if bin_count > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (bin_count / n_total) * np.abs(bin_acc - bin_conf)

    return float(ece)


# Normalised Knowledge Divergence (NKD)
@overload
def NKD(
    probs: np.ndarray,
    eps: float = ...,
    return_mean: Literal[True] = ...,
) -> float: ...


@overload
def NKD(
    probs: np.ndarray,
    eps: float = ...,
    return_mean: Literal[False] = ...,
) -> np.ndarray: ...


def NKD(
    probs: np.ndarray,
    eps: float = 1e-12,
    return_mean: bool = True,
) -> float | np.ndarray:
    """Computes Normalised Knowledge Divergence (NKD) against a uniform prior."""
    probs = np.asarray(probs, dtype=np.float64)
    single_instance = probs.ndim == 1
    if single_instance:
        probs = probs[np.newaxis, :]

    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(
            "probs must have shape [N, K] with K >= 2 canonical candidates."
        )
    if np.any(probs < 0.0) or not np.allclose(
        probs.sum(axis=1), 1.0, atol=1e-5
    ):
        raise ValueError(
            "Each row in probs must be a valid probability distribution summing"
            " to 1."
        )

    n_classes = probs.shape[1]
    prior = np.full(shape=(1, n_classes), fill_value=1.0 / n_classes)
    probs_safe = np.clip(probs, eps, 1.0)

    kl_div = np.sum(
        np.where(probs > 0, probs * np.log(probs_safe / prior), 0.0), axis=1
    )
    nkd_scores = 1.0 - np.exp(-kl_div)

    if single_instance:
        return float(nkd_scores[0])
    return float(np.mean(nkd_scores)) if return_mean else nkd_scores


# Coverage and Selective Risk (CSR)
def CSR(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Computes Coverage Phi(tau) and Selective Risk R(tau) at a threshold tau."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidences = np.asarray(confidences, dtype=np.float64)

    if not (len(y_true) == len(y_pred) == len(confidences)):
        raise ValueError(
            "y_true, y_pred, and confidences must have the same length."
        )
    if len(y_true) == 0:
        raise ValueError("Input arrays must not be empty.")

    covered_mask = confidences >= threshold
    n_covered = np.sum(covered_mask)
    n_total = len(y_true)

    coverage = float(n_covered / n_total)
    if n_covered == 0:
        return 0.0, 0.0

    losses = (y_pred[covered_mask] != y_true[covered_mask]).astype(np.float64)
    selective_risk = float(np.mean(losses))

    return coverage, selective_risk


# Area Under the Risk-Coverage Curve (AURC)
@overload
def AURC(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    return_curve: Literal[False] = ...,
) -> float: ...


@overload
def AURC(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    return_curve: Literal[True] = ...,
) -> tuple[float, np.ndarray, np.ndarray]: ...


def AURC(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    return_curve: bool = False,
) -> float | tuple[float, np.ndarray, np.ndarray]:
    """Computes Area Under the Risk-Coverage Curve (AURC) via trapezoidal integration."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidences = np.asarray(confidences, dtype=np.float64)

    if not (len(y_true) == len(y_pred) == len(confidences)):
        raise ValueError(
            "y_true, y_pred, and confidences must have the same length."
        )
    n_total = len(y_true)
    if n_total == 0:
        raise ValueError("Input arrays must not be empty.")
    if np.any((confidences < 0.0) | (confidences > 1.0)):
        raise ValueError("All confidence scores must lie in [0, 1].")

    sorted_idx = np.argsort(-confidences)
    sorted_conf = confidences[sorted_idx]
    sorted_losses = (y_pred[sorted_idx] != y_true[sorted_idx]).astype(
        np.float64
    )

    distinct_value_indices = np.where(np.diff(sorted_conf))[0]
    threshold_idxs = np.r_[distinct_value_indices, n_total - 1]

    cum_losses = np.cumsum(sorted_losses)[threshold_idxs]
    counts = threshold_idxs + 1

    coverages = np.r_[0.0, counts / n_total]
    risks = np.r_[0.0, cum_losses / counts]

    aurc = float(_trapezoid(risks, coverages))

    if return_curve:
        return aurc, coverages, risks
    return aurc


# AUROC and AUPR
@overload
def oot_auroc_and_aupr(
    y_true: np.ndarray,
    confidences: np.ndarray,
    oot_label: str | None = ...,
    return_curves: Literal[False] = ...,
) -> tuple[float, float]: ...


@overload
def oot_auroc_and_aupr(
    y_true: np.ndarray,
    confidences: np.ndarray,
    oot_label: str | None = ...,
    return_curves: Literal[True] = ...,
) -> tuple[float, float, dict[str, tuple[np.ndarray, np.ndarray]]]: ...


def oot_auroc_and_aupr(
    y_true: np.ndarray,
    confidences: np.ndarray,
    oot_label: str | None = "<OOT>",
    return_curves: bool = False,
) -> (
    tuple[float, float]
    | tuple[float, float, dict[str, tuple[np.ndarray, np.ndarray]]]
):
    """Computes AUROC and AUPR for Out-of-Taxonomy (OOT) detection using u(v) = 1 - c(v)."""
    y_true = np.asarray(y_true)
    confidences = np.asarray(confidences, dtype=np.float64)

    if len(y_true) != len(confidences):
        raise ValueError("y_true and confidences must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Input arrays must not be empty.")
    if np.any((confidences < 0.0) | (confidences > 1.0)):
        raise ValueError("All confidence scores must lie in [0, 1].")

    if oot_label is None:
        is_oot = np.array([y is None for y in y_true], dtype=np.float64)
    else:
        is_oot = (y_true == oot_label).astype(np.float64)

    n_pos = np.sum(is_oot)
    n_neg = len(is_oot) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "Both in-taxonomy (D_in) and OOT (D_oot) samples must be present."
        )

    uncertainties = 1.0 - confidences
    sorted_idx = np.argsort(-uncertainties)
    sorted_u = uncertainties[sorted_idx]
    sorted_z = is_oot[sorted_idx]

    distinct_value_indices = np.where(np.diff(sorted_u))[0]
    threshold_idxs = np.r_[distinct_value_indices, len(sorted_z) - 1]

    tps = np.cumsum(sorted_z)[threshold_idxs]
    fps = (threshold_idxs + 1) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    auroc = float(_trapezoid(tpr, fpr))
    precisions = tps / (tps + fps)
    recalls = tps / n_pos

    recalls_curve = np.r_[0.0, recalls]
    precisions_curve = np.r_[1.0, precisions]
    aupr = float(np.sum(np.diff(recalls_curve) * precisions))

    if return_curves:
        curves = {
            "roc": (fpr, tpr),
            "pr": (recalls_curve, precisions_curve),
        }
        return auroc, aupr, curves

    return auroc, aupr


# FPR@95% TPR
@overload
def fpr_at_95_tpr(
    y_true: np.ndarray,
    confidences: np.ndarray,
    oot_label: str | None = ...,
    target_tpr: float = ...,
    return_threshold: Literal[False] = ...,
) -> float: ...


@overload
def fpr_at_95_tpr(
    y_true: np.ndarray,
    confidences: np.ndarray,
    oot_label: str | None = ...,
    target_tpr: float = ...,
    return_threshold: Literal[True] = ...,
) -> tuple[float, float]: ...


def fpr_at_95_tpr(
    y_true: np.ndarray,
    confidences: np.ndarray,
    oot_label: str | None = "<OOT>",
    target_tpr: float = 0.95,
    return_threshold: bool = False,
) -> float | tuple[float, float]:
    """Computes FPR@95% TPR on OOT inputs when retaining 95% of valid in-taxonomy inputs."""
    y_true = np.asarray(y_true)
    confidences = np.asarray(confidences, dtype=np.float64)

    if len(y_true) != len(confidences):
        raise ValueError("y_true and confidences must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Input arrays must not be empty.")
    if np.any((confidences < 0.0) | (confidences > 1.0)):
        raise ValueError("All confidence scores must lie in [0, 1].")

    if oot_label is None:
        is_oot = np.array([y is None for y in y_true], dtype=bool)
    else:
        is_oot = y_true == oot_label

    in_conf = confidences[~is_oot]
    oot_conf = confidences[is_oot]

    if len(in_conf) == 0 or len(oot_conf) == 0:
        raise ValueError(
            "Both in-taxonomy (D_in) and OOT (D_oot) samples must be present."
        )

    candidate_taus = np.unique(in_conf)
    in_retention = np.mean(
        in_conf[np.newaxis, :] >= candidate_taus[:, np.newaxis], axis=1
    )

    valid_taus = candidate_taus[in_retention >= target_tpr]
    tau_95 = float(np.max(valid_taus)) if len(valid_taus) > 0 else 0.0
    fpr95 = float(np.mean(oot_conf >= tau_95))

    if return_threshold:
        return fpr95, tau_95
    return fpr95


# Unified Evaluation Wrapper
def evaluate_all(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    probs: np.ndarray | None = None,
    threshold: float = 0.5,
    oot_label: str | None = "<OOT>",
    n_bins: int = 15,
) -> dict[str, float]:
    """Runs the complete Section 3.2 UQ evaluation suite."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidences = np.asarray(confidences, dtype=np.float64)

    in_mask = (
        np.array([y is not None for y in y_true], dtype=bool)
        if oot_label is None
        else (y_true != oot_label)
    )

    cov, risk = CSR(y_true, y_pred, confidences, threshold=threshold)
    auroc, aupr = oot_auroc_and_aupr(y_true, confidences, oot_label=oot_label)
    fpr95, tau95 = fpr_at_95_tpr(
        y_true, confidences, oot_label=oot_label, return_threshold=True
    )

    results = {
        "ECE": ECE(
            y_true[in_mask],
            y_pred[in_mask],
            confidences[in_mask],
            n_bins=n_bins,
        ),
        f"Coverage@{threshold}": cov,
        f"SelectiveRisk@{threshold}": risk,
        "AURC": AURC(y_true, y_pred, confidences),
        "OOT_AUROC": auroc,
        "OOT_AUPR": aupr,
        "FPR@95TPR": fpr95,
        "Tau_95": tau95,
    }

    if probs is not None:
        results["Mean_NKD"] = NKD(probs, return_mean=True)

    return results


# --- Plotting Functions ---


def plot_risk_coverage_curves(
    models_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    save_path: str | None = "risk_coverage_curve.pdf",
) -> Figure:
    """Plots Risk-Coverage curves and AURC values for one or more normalisers."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for model_name, (y_true, y_pred, confidences) in models_data.items():
        aurc, coverages, risks = AURC(
            y_true, y_pred, confidences, return_curve=True
        )
        ax.plot(
            coverages,
            risks,
            linewidth=2,
            label=f"{model_name} (AURC = {aurc:.4f})",
        )

    ax.set_xlabel(r"Coverage $\Phi(\tau)$", fontsize=11)
    ax.set_ylabel(r"Selective Risk $\mathcal{R}(\tau)$", fontsize=11)
    ax.set_title("Risk–Coverage Curves Across Normalisers", fontsize=12)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    model_name: str = "Normaliser",
    n_bins: int = 10,
    oot_label: str | None = "<OOT>",
    save_path: str | None = "reliability_diagram.pdf",
) -> Figure:
    """Plots a calibration reliability diagram strictly on D_in."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidences = np.asarray(confidences, dtype=np.float64)

    in_mask = (
        np.array([y is not None for y in y_true], dtype=bool)
        if oot_label is None
        else (y_true != oot_label)
    )
    y_t, y_p, conf = y_true[in_mask], y_pred[in_mask], confidences[in_mask]

    ece = ECE(y_t, y_p, conf, n_bins=n_bins)
    accuracies = (y_p == y_t).astype(np.float64)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)

    bin_centers, bin_accs = [], []
    for m in range(n_bins):
        lower, upper = bin_boundaries[m], bin_boundaries[m + 1]
        in_bin = (
            (conf >= lower) & (conf <= upper)
            if m == 0
            else (conf > lower) & (conf <= upper)
        )
        if np.sum(in_bin) > 0:
            bin_centers.append((lower + upper) / 2.0)
            bin_accs.append(np.mean(accuracies[in_bin]))

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect Calibration",
    )

    bar_width = 1.0 / n_bins
    ax.bar(
        bin_centers,
        bin_accs,
        width=bar_width * 0.9,
        alpha=0.75,
        edgecolor="black",
        label=f"{model_name} (ECE = {ece:.4f})",
    )

    ax.set_xlabel(r"Predicted Confidence $c(v)$", fontsize=11)
    ax.set_ylabel(
        r"Empirical Accuracy on $\mathcal{D}_{\mathrm{in}}$", fontsize=11
    )
    ax.set_title(f"Reliability Diagram: {model_name}", fontsize=12)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_oot_curves(
    models_data: dict[str, tuple[np.ndarray, np.ndarray]],
    oot_label: str | None = "<OOT>",
    save_path: str | None = "oot_roc_pr_curves.pdf",
) -> Figure:
    """Plots side-by-side ROC and Precision-Recall curves for OOT detection."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for model_name, (y_true, confidences) in models_data.items():
        auroc, aupr, curves = oot_auroc_and_aupr(
            y_true, confidences, oot_label=oot_label, return_curves=True
        )
        fpr, tpr = curves["roc"]
        recalls, precisions = curves["pr"]

        ax_roc.plot(
            fpr, tpr, linewidth=2, label=f"{model_name} (AUROC = {auroc:.4f})"
        )
        ax_pr.step(
            recalls,
            precisions,
            where="post",
            linewidth=2,
            label=f"{model_name} (AUPR = {aupr:.4f})",
        )

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
    ax_roc.set_xlabel("False Positive Rate (FPR)", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate (OOT Recall)", fontsize=11)
    ax_roc.set_title("OOT Detection: ROC Curve", fontsize=12)
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.grid(True, linestyle="--", alpha=0.4)
    ax_roc.legend(loc="lower right", frameon=True)

    ax_pr.set_xlabel("Recall (OOT Sensitivity)", fontsize=11)
    ax_pr.set_ylabel("Precision", fontsize=11)
    ax_pr.set_title("OOT Detection: Precision–Recall Curve", fontsize=12)
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.grid(True, linestyle="--", alpha=0.4)
    ax_pr.legend(loc="lower left", frameon=True)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
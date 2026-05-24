from __future__ import annotations

from pathlib import Path
import math
from typing import Dict, Iterable, List, Mapping, Optional

from experiments.chapter4.baselines import algorithm_catalog
from experiments.chapter4.metrics import EpisodeRecord, compute_chapter4_metrics, metric_value, write_json


def _rule_metrics(payload: Mapping[str, object], rule: str) -> Mapping[str, object]:
    by_rule = payload.get("by_rule", {})
    if isinstance(by_rule, Mapping):
        value = by_rule.get(rule, {})
        if isinstance(value, Mapping):
            return value
    return {}


def _algorithm_rule_metrics(payload: Mapping[str, object], algorithm: str, rule: str) -> Mapping[str, object]:
    by_algorithm = payload.get("by_algorithm_rule", {})
    if not isinstance(by_algorithm, Mapping):
        return {}
    rule_groups = by_algorithm.get(algorithm, {})
    if not isinstance(rule_groups, Mapping):
        return {}
    value = rule_groups.get(rule, {})
    return value if isinstance(value, Mapping) else {}


def summarize_rule_adaptation(metrics_payload: Mapping[str, object]) -> Dict[str, object]:
    r0 = _rule_metrics(metrics_payload, "R0")
    r1 = _rule_metrics(metrics_payload, "R1")
    r2 = _rule_metrics(metrics_payload, "R2")
    r0_sr = metric_value(r0, "SR")
    r1_sr = metric_value(r1, "SR")
    r2_sr = metric_value(r2, "SR")
    r0_ror = metric_value(r0, "ROR")
    r1_ror = metric_value(r1, "ROR")
    r2_ror = metric_value(r2, "ROR")

    return {
        "r1_new_rule_adaptation": {
            "SR": r1_sr,
            "ROR": r1_ror,
            "VR": metric_value(r1, "VR"),
            "TPR": metric_value(r1, "TPR"),
            "delta_SR_vs_R0": r1_sr - r0_sr,
            "delta_ROR_vs_R0": r1_ror - r0_ror,
        },
        "r2_new_rule_adaptation": {
            "SR": r2_sr,
            "ROR": r2_ror,
            "VR": metric_value(r2, "VR"),
            "TPR": metric_value(r2, "TPR"),
            "delta_SR_vs_R0": r2_sr - r0_sr,
            "delta_ROR_vs_R0": r2_ror - r0_ror,
        },
    }


def summarize_r0_compatibility(metrics_payload: Mapping[str, object]) -> Dict[str, object]:
    r0 = _rule_metrics(metrics_payload, "R0")
    return {
        "SR": metric_value(r0, "SR"),
        "ROR": metric_value(r0, "ROR"),
        "VR": metric_value(r0, "VR"),
        "TPR": metric_value(r0, "TPR"),
        "compatible": metric_value(r0, "SR") >= 80.0 and metric_value(r0, "VR") <= 5.0,
    }


def summarize_parameter_efficiency(
    metrics_payload: Mapping[str, object],
    parameter_counts: Optional[Mapping[str, int]] = None,
) -> Dict[str, object]:
    parameter_counts = parameter_counts or {}
    rows: List[Dict[str, object]] = []
    catalog = algorithm_catalog()
    for algorithm, definition in catalog.items():
        r1 = _algorithm_rule_metrics(metrics_payload, algorithm, "R1")
        r2 = _algorithm_rule_metrics(metrics_payload, algorithm, "R2")
        adaptation_score = _mean_available(
            (
                metric_value(r1, "SR"),
                100.0 - metric_value(r1, "ROR"),
                metric_value(r2, "SR"),
                100.0 - metric_value(r2, "VR"),
            )
        )
        trainable_parameters = int(parameter_counts.get(algorithm, 0))
        rows.append(
            {
                "algorithm": algorithm,
                "display_name": definition["display_name"],
                "trainable_scope": definition["trainable_scope"],
                "parameter_efficiency_rank": definition["parameter_efficiency_rank"],
                "trainable_parameters": trainable_parameters,
                "adaptation_score": adaptation_score,
                "score_per_1k_parameters": adaptation_score / (trainable_parameters / 1000.0)
                if trainable_parameters > 0
                else None,
            }
        )
    rows.sort(key=lambda row: (row["adaptation_score"], -int(row["parameter_efficiency_rank"])), reverse=True)
    return {"ranking": rows}


def _mean_available(values: Iterable[float]) -> float:
    samples = [float(value) for value in values if not math.isnan(float(value))]
    return sum(samples) / len(samples) if samples else 0.0


def build_chapter4_analysis(
    records: Iterable[EpisodeRecord],
    *,
    parameter_counts: Optional[Mapping[str, int]] = None,
) -> Dict[str, object]:
    metrics_payload = compute_chapter4_metrics(records)
    return {
        "metrics": metrics_payload,
        "r1_r2_new_rule_adaptation": summarize_rule_adaptation(metrics_payload),
        "r0_compatibility": summarize_r0_compatibility(metrics_payload),
        "parameter_efficiency_tradeoff": summarize_parameter_efficiency(metrics_payload, parameter_counts),
        "algorithm_catalog": algorithm_catalog(),
    }


def render_text_summary(analysis_payload: Mapping[str, object]) -> str:
    r0 = analysis_payload.get("r0_compatibility", {})
    adaptation = analysis_payload.get("r1_r2_new_rule_adaptation", {})
    tradeoff = analysis_payload.get("parameter_efficiency_tradeoff", {})

    lines = ["Chapter 4 RCPA comparison summary", ""]
    if isinstance(r0, Mapping):
        lines.append(
            "R0 compatibility: "
            f"SR={float(r0.get('SR', 0.0)):.3f}, "
            f"ROR={float(r0.get('ROR', 0.0)):.3f}, "
            f"VR={float(r0.get('VR', 0.0)):.3f}, "
            f"TPR={float(r0.get('TPR', 0.0)):.3f}"
        )
    if isinstance(adaptation, Mapping):
        for key, label in (("r1_new_rule_adaptation", "R1 adaptation"), ("r2_new_rule_adaptation", "R2 adaptation")):
            item = adaptation.get(key, {})
            if isinstance(item, Mapping):
                lines.append(
                    f"{label}: "
                    f"SR={float(item.get('SR', 0.0)):.3f}, "
                    f"ROR={float(item.get('ROR', 0.0)):.3f}, "
                    f"VR={float(item.get('VR', 0.0)):.3f}, "
                    f"TPR={float(item.get('TPR', 0.0)):.3f}"
                )
    if isinstance(tradeoff, Mapping):
        ranking = tradeoff.get("ranking", [])
        if isinstance(ranking, list) and ranking:
            lines.extend(["", "Parameter efficiency / tradeoff:"])
            for row in ranking:
                if isinstance(row, Mapping):
                    lines.append(
                        f"- {row.get('display_name')}: "
                        f"adaptation_score={float(row.get('adaptation_score', 0.0)):.3f}, "
                        f"trainable_parameters={row.get('trainable_parameters')}"
                    )
    return "\n".join(lines) + "\n"


def write_analysis_outputs(
    analysis_payload: Mapping[str, object],
    *,
    json_path: Optional[Path] = None,
    text_path: Optional[Path] = None,
) -> None:
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(json_path, analysis_payload)
    if text_path is not None:
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(render_text_summary(analysis_payload), encoding="utf-8")

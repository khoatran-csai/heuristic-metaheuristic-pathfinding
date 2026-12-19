"""Strict JSON exports: nonfinite values become null (e.g. infeasible costs)."""
import json
import math
from dataclasses import asdict
from pathlib import Path

from src.core.types import PlanResult


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def save_plan_result(result: PlanResult, filepath, **context) -> None:
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = dict(result=asdict(result), **context)
    target.write_text(json.dumps(json_safe(data), ensure_ascii=False, indent=2,
                                 allow_nan=False) + '\n', encoding='utf-8')

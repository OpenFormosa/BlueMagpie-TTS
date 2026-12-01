"""Text-only duration priors and inference-time stop guidance.

The quantile artifact intentionally stores only aggregate statistics and a
source hash. It never stores calibration text, audio paths, or sample ids.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .text_normalization import count_speech_units, normalize_tts_text


DURATION_PRIOR_VERSION = 1
QUANTILE_LEVELS: dict[str, float] = {
    "q05": 0.05,
    "q50": 0.50,
    "q95": 0.95,
    "q99": 0.99,
}
QUANTILE_NAMES = tuple(QUANTILE_LEVELS)
CONSTANT_STEPS_PER_SPEECH_UNIT = 1.5


def terminal_punctuation_class(text: str) -> str:
    normalized = normalize_tts_text(text).rstrip()
    while normalized and normalized[-1] in "'\"”’）)]}】」』":
        normalized = normalized[:-1].rstrip()
    final = normalized[-1:] if normalized else ""
    if final in "。！？.!?":
        return "sentence"
    if final in "；;：:":
        return "semicolon"
    if final in "，,、":
        return "comma"
    return "none"


def has_ascii_or_code_switch(text: str) -> bool:
    return any(character.isascii() and character.isalnum() for character in normalize_tts_text(text))


@dataclass(frozen=True)
class DurationExample:
    text: str
    speech_units: int
    target_steps: int
    punctuation_class: str
    has_ascii: bool

    @classmethod
    def from_text(cls, text: str, target_steps: int) -> "DurationExample":
        normalized = normalize_tts_text(text)
        speech_units = count_speech_units(normalized)
        if speech_units < 1:
            raise ValueError("duration examples must contain at least one speech unit")
        if int(target_steps) < 1:
            raise ValueError("target latent steps must be positive")
        return cls(
            text=normalized,
            speech_units=int(speech_units),
            target_steps=int(target_steps),
            punctuation_class=terminal_punctuation_class(normalized),
            has_ascii=has_ascii_or_code_switch(normalized),
        )


def duration_source_hash(examples: Sequence[DurationExample]) -> str:
    rows = sorted(
        (
            example.text,
            int(example.speech_units),
            int(example.target_steps),
            example.punctuation_class,
            bool(example.has_ascii),
        )
        for example in examples
    )
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot compute quantiles from an empty sequence")
    return {
        name: float(np.quantile(array, level, method="linear"))
        for name, level in QUANTILE_LEVELS.items()
    }


def _group_keys(example: DurationExample) -> tuple[str, str, str]:
    ascii_value = int(example.has_ascii)
    return (
        f"punctuation:{example.punctuation_class}|ascii:{ascii_value}",
        f"punctuation:{example.punctuation_class}",
        f"ascii:{ascii_value}",
    )


def _fit_table(
    examples: Sequence[DurationExample],
    *,
    global_ratio_quantiles: Mapping[str, float],
    max_speech_units: int,
    bucket_width: int,
    min_bucket_count: int,
    shrinkage_strength: float,
) -> dict[str, Any]:
    bucket_width = max(1, int(bucket_width))
    min_bucket_count = max(1, int(min_bucket_count))
    max_speech_units = max(1, int(max_speech_units))
    buckets: list[dict[str, Any]] = []

    for start in range(1, max_speech_units + 1, bucket_width):
        end = min(max_speech_units, start + bucket_width - 1)
        members = [example for example in examples if start <= example.speech_units <= end]
        count = len(members)
        if members:
            raw = _quantiles([example.target_steps / float(example.speech_units) for example in members])
        else:
            raw = {name: float(global_ratio_quantiles[name]) for name in QUANTILE_NAMES}

        base_weight = count / float(count + max(0.0, float(shrinkage_strength))) if count else 0.0
        sparse_scale = min(1.0, count / float(min_bucket_count))
        local_weight = float(base_weight * sparse_scale)
        shrunk = {
            name: float(
                local_weight * raw[name]
                + (1.0 - local_weight) * float(global_ratio_quantiles[name])
            )
            for name in QUANTILE_NAMES
        }
        anchor_units = (start + end) / 2.0
        buckets.append(
            {
                "min_speech_units": start,
                "max_speech_units": end,
                "sample_count": count,
                "local_weight": local_weight,
                "uses_global_shrinkage": bool(count < min_bucket_count),
                "raw_steps_per_unit_quantiles": raw,
                "steps_per_unit_quantiles": shrunk,
                "anchor_step_quantiles": {
                    name: float(shrunk[name] * anchor_units) for name in QUANTILE_NAMES
                },
            }
        )

    monotonic: dict[str, list[float]] = {name: [] for name in QUANTILE_NAMES}
    for speech_units in range(1, max_speech_units + 1):
        bucket_index = min((speech_units - 1) // bucket_width, len(buckets) - 1)
        bucket = buckets[bucket_index]
        candidates = {
            name: float(bucket["steps_per_unit_quantiles"][name]) * speech_units
            for name in QUANTILE_NAMES
        }
        previous_quantile = 0.0
        for name in QUANTILE_NAMES:
            previous_unit = monotonic[name][-1] if monotonic[name] else 0.0
            value = max(float(candidates[name]), previous_unit, previous_quantile)
            monotonic[name].append(value)
            previous_quantile = value

    return {
        "sample_count": len(examples),
        "bucket_width": bucket_width,
        "max_speech_units": max_speech_units,
        "buckets": buckets,
        "monotonic_step_quantiles": monotonic,
    }


def _fit_core(
    examples: Sequence[DurationExample],
    *,
    bucket_width: int,
    min_bucket_count: int,
    min_group_count: int,
    shrinkage_strength: float,
) -> dict[str, Any]:
    if len(examples) < 2:
        raise ValueError("at least two duration examples are required")
    ratios = [example.target_steps / float(example.speech_units) for example in examples]
    global_quantiles = _quantiles(ratios)
    max_units = max(example.speech_units for example in examples)
    default_table = _fit_table(
        examples,
        global_ratio_quantiles=global_quantiles,
        max_speech_units=max_units,
        bucket_width=bucket_width,
        min_bucket_count=min_bucket_count,
        shrinkage_strength=shrinkage_strength,
    )

    grouped: dict[str, list[DurationExample]] = {}
    for example in examples:
        for key in _group_keys(example):
            grouped.setdefault(key, []).append(example)
    conditional_tables = {
        key: _fit_table(
            members,
            global_ratio_quantiles=global_quantiles,
            max_speech_units=max_units,
            bucket_width=bucket_width,
            min_bucket_count=min_bucket_count,
            shrinkage_strength=shrinkage_strength,
        )
        for key, members in sorted(grouped.items())
        if len(members) >= max(1, int(min_group_count))
    }
    return {
        "version": DURATION_PRIOR_VERSION,
        "kind": "bluemagpie_quantile_duration_prior",
        "quantiles": dict(QUANTILE_LEVELS),
        "global_fallback": {
            "sample_count": len(examples),
            "steps_per_unit_quantiles": global_quantiles,
        },
        "default_table": default_table,
        "conditional_tables": conditional_tables,
        "fit": {
            "bucket_width": max(1, int(bucket_width)),
            "min_bucket_count": max(1, int(min_bucket_count)),
            "min_group_count": max(1, int(min_group_count)),
            "shrinkage_strength": float(shrinkage_strength),
        },
    }


class QuantileDurationPrior:
    def __init__(self, artifact: Mapping[str, Any]):
        self.artifact = dict(artifact)
        if int(self.artifact.get("version", -1)) != DURATION_PRIOR_VERSION:
            raise ValueError(f"unsupported duration prior version: {self.artifact.get('version')!r}")
        if self.artifact.get("kind") != "bluemagpie_quantile_duration_prior":
            raise ValueError("not a BlueMagpie quantile duration prior")
        self.global_ratios = {
            name: float(self.artifact["global_fallback"]["steps_per_unit_quantiles"][name])
            for name in QUANTILE_NAMES
        }
        self.default_table = self.artifact["default_table"]
        self.conditional_tables = dict(self.artifact.get("conditional_tables") or {})
        self._validate_table(self.default_table)
        for table in self.conditional_tables.values():
            self._validate_table(table)

    @staticmethod
    def _validate_table(table: Mapping[str, Any]) -> None:
        max_units = int(table["max_speech_units"])
        values = table["monotonic_step_quantiles"]
        previous_by_name = {name: 0.0 for name in QUANTILE_NAMES}
        for index in range(max_units):
            previous_quantile = 0.0
            for name in QUANTILE_NAMES:
                series = values[name]
                if len(series) != max_units:
                    raise ValueError(f"duration prior table has invalid {name} length")
                value = float(series[index])
                if value < previous_by_name[name] or value < previous_quantile:
                    raise ValueError("duration prior quantiles must be monotonic and non-crossing")
                previous_by_name[name] = value
                previous_quantile = value

    @classmethod
    def load(cls, path: str | Path) -> "QuantileDurationPrior":
        with Path(path).open("r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        if not isinstance(artifact, dict):
            raise ValueError("duration prior JSON must contain an object")
        return cls(artifact)

    def _table_for_text(self, text: str) -> Mapping[str, Any]:
        probe = DurationExample.from_text(text, target_steps=1)
        for key in _group_keys(probe):
            if key in self.conditional_tables:
                return self.conditional_tables[key]
        return self.default_table

    def predict_quantiles(self, text: str) -> dict[str, float]:
        speech_units = count_speech_units(text)
        if speech_units < 1:
            raise ValueError("duration prior requires target text with at least one speech unit")
        table = self._table_for_text(text)
        max_units = int(table["max_speech_units"])
        values = table["monotonic_step_quantiles"]
        predicted: dict[str, float] = {}
        previous_quantile = 0.0
        for name in QUANTILE_NAMES:
            if speech_units <= max_units:
                value = float(values[name][speech_units - 1])
            else:
                value = max(
                    float(values[name][-1]),
                    float(self.global_ratios[name]) * speech_units,
                )
            value = max(value, previous_quantile)
            predicted[name] = value
            previous_quantile = value
        return predicted


def _cross_validated_errors(
    examples: Sequence[DurationExample],
    *,
    folds: int,
    bucket_width: int,
    min_bucket_count: int,
    min_group_count: int,
    shrinkage_strength: float,
) -> dict[str, Any]:
    fold_count = min(max(2, int(folds)), len(examples))
    ordered = sorted(
        examples,
        key=lambda example: hashlib.sha256(
            f"{example.text}\0{example.target_steps}".encode("utf-8")
        ).hexdigest(),
    )
    errors: list[float] = []
    constant_errors: list[float] = []
    for fold in range(fold_count):
        held_out = [example for index, example in enumerate(ordered) if index % fold_count == fold]
        train = [example for index, example in enumerate(ordered) if index % fold_count != fold]
        if len(train) < 2 or not held_out:
            continue
        prior = QuantileDurationPrior(
            _fit_core(
                train,
                bucket_width=bucket_width,
                min_bucket_count=min_bucket_count,
                min_group_count=min_group_count,
                shrinkage_strength=shrinkage_strength,
            )
        )
        for example in held_out:
            prediction = prior.predict_quantiles(example.text)["q50"]
            errors.append(abs(prediction - example.target_steps) / float(example.target_steps))
            constant = CONSTANT_STEPS_PER_SPEECH_UNIT * example.speech_units
            constant_errors.append(abs(constant - example.target_steps) / float(example.target_steps))
    if not errors:
        raise ValueError("not enough samples for cross-validation")
    return {
        "method": "deterministic_kfold",
        "folds": fold_count,
        "sample_count": len(errors),
        "mean_relative_error": float(np.mean(errors)),
        "p95_relative_error": float(np.percentile(errors, 95)),
        "constant_1_5_mean_relative_error": float(np.mean(constant_errors)),
        "constant_1_5_p95_relative_error": float(np.percentile(constant_errors, 95)),
    }


def fit_quantile_duration_prior(
    examples: Iterable[DurationExample],
    *,
    source_role: str,
    source_hash: str | None = None,
    bucket_width: int = 4,
    min_bucket_count: int = 8,
    min_group_count: int = 24,
    shrinkage_strength: float = 16.0,
    cv_folds: int = 5,
) -> dict[str, Any]:
    rows = list(examples)
    if len(rows) < 3:
        raise ValueError("at least three duration examples are required for cross-validation")
    if source_role not in {"training", "calibration"}:
        raise ValueError("source_role must be training or calibration")
    artifact = _fit_core(
        rows,
        bucket_width=bucket_width,
        min_bucket_count=min_bucket_count,
        min_group_count=min_group_count,
        shrinkage_strength=shrinkage_strength,
    )
    artifact["source"] = {
        "role": source_role,
        "sha256": source_hash or duration_source_hash(rows),
        "sample_count": len(rows),
    }
    artifact["cross_validation"] = _cross_validated_errors(
        rows,
        folds=cv_folds,
        bucket_width=bucket_width,
        min_bucket_count=min_bucket_count,
        min_group_count=min_group_count,
        shrinkage_strength=shrinkage_strength,
    )
    return artifact


@dataclass(frozen=True)
class DurationPriorBounds:
    speech_units: int
    lower: int
    median: int
    q95: int
    upper: int
    lower_quantile: str
    upper_quantile: str


@dataclass(frozen=True)
class DurationStopDecision:
    adjusted_probability: float
    logit_bias: float
    block_stop: bool
    force_upper_stop: bool
    relative_position: float


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


class DurationStopPolicy:
    """Piecewise duration hazard applied only to stop decisions."""

    def __init__(
        self,
        *,
        mode: str,
        bounds: DurationPriorBounds | None,
        hazard_strength: float,
        force_upper: bool,
    ):
        if mode not in {"off", "constant", "quantile", "head"}:
            raise ValueError(f"unsupported duration stop guidance: {mode!r}")
        if float(hazard_strength) < 0:
            raise ValueError("duration_hazard_strength must be non-negative")
        if mode != "off" and bounds is None:
            raise ValueError("enabled duration guidance requires bounds")
        self.mode = mode
        self.bounds = bounds
        self.hazard_strength = float(hazard_strength)
        self.force_upper = bool(force_upper)

    @property
    def enabled(self) -> bool:
        return self.mode != "off" and self.bounds is not None

    @classmethod
    def for_text(
        cls,
        text: str,
        *,
        mode: str = "off",
        quantile_prior: QuantileDurationPrior | None = None,
        lower_quantile: str = "q05",
        upper_quantile: str = "q99",
        hazard_strength: float = 1.0,
        force_upper: bool = True,
    ) -> "DurationStopPolicy":
        if mode == "off":
            return cls(mode="off", bounds=None, hazard_strength=hazard_strength, force_upper=force_upper)
        if lower_quantile not in QUANTILE_NAMES or upper_quantile not in QUANTILE_NAMES:
            raise ValueError("duration quantiles must be one of q05, q50, q95, q99")
        if QUANTILE_LEVELS[lower_quantile] > QUANTILE_LEVELS[upper_quantile]:
            raise ValueError("duration lower quantile must not exceed upper quantile")
        speech_units = count_speech_units(text)
        if speech_units < 1:
            raise ValueError("duration guidance requires target text with at least one speech unit")
        if mode == "constant":
            point = max(1, int(math.ceil(CONSTANT_STEPS_PER_SPEECH_UNIT * speech_units)))
            lower = median = q95 = upper = point
        elif mode == "quantile":
            if quantile_prior is None:
                raise ValueError("quantile duration guidance requires a duration prior")
            values = quantile_prior.predict_quantiles(text)
            lower = max(1, int(math.floor(values[lower_quantile])))
            upper = max(lower, int(math.ceil(values[upper_quantile])))
            median = min(upper, max(lower, _round_half_up(values["q50"])))
            q95 = min(upper, max(median, int(math.ceil(values["q95"]))))
        else:
            raise ValueError(f"unsupported duration stop guidance: {mode!r}")
        return cls(
            mode=mode,
            bounds=DurationPriorBounds(
                speech_units=speech_units,
                lower=lower,
                median=median,
                q95=q95,
                upper=upper,
                lower_quantile=lower_quantile,
                upper_quantile=upper_quantile,
            ),
            hazard_strength=hazard_strength,
            force_upper=force_upper,
        )

    @classmethod
    def for_predicted_steps(
        cls,
        predicted_steps: float,
        *,
        speech_units: int,
        lower_ratio: float = 0.9,
        upper_ratio: float = 1.4,
        hazard_strength: float = 1.0,
        force_upper: bool = True,
    ) -> "DurationStopPolicy":
        """Build a soft stop window around the model duration-head estimate."""

        predicted = float(predicted_steps)
        if not math.isfinite(predicted):
            raise ValueError("duration head prediction must be finite")
        predicted = max(1.0, predicted)
        lower_ratio = float(lower_ratio)
        upper_ratio = float(upper_ratio)
        if not 0.0 < lower_ratio <= 1.0:
            raise ValueError("duration head lower ratio must be in (0, 1]")
        if upper_ratio < 1.0:
            raise ValueError("duration head upper ratio must be >= 1")
        lower = max(1, int(math.floor(predicted * lower_ratio)))
        median = max(lower, _round_half_up(predicted))
        q95_ratio = 1.0 + (upper_ratio - 1.0) * 0.5
        q95 = max(median, int(math.ceil(predicted * q95_ratio)))
        upper = max(q95, int(math.ceil(predicted * upper_ratio)))
        return cls(
            mode="head",
            bounds=DurationPriorBounds(
                speech_units=max(1, int(speech_units)),
                lower=lower,
                median=median,
                q95=q95,
                upper=upper,
                lower_quantile="head_lower",
                upper_quantile="head_upper",
            ),
            hazard_strength=hazard_strength,
            force_upper=force_upper,
        )

    def apply(self, raw_probability: float, generated_steps: int) -> DurationStopDecision:
        probability = min(1.0 - 1.0e-6, max(1.0e-6, float(raw_probability)))
        if not self.enabled:
            return DurationStopDecision(probability, 0.0, False, False, 0.0)
        assert self.bounds is not None
        step = int(generated_steps)
        lower = self.bounds.lower
        median = self.bounds.median
        q95 = self.bounds.q95
        upper = self.bounds.upper
        strength = self.hazard_strength

        if upper == lower:
            relative_position = 0.0 if step < lower else 1.0
        else:
            relative_position = min(1.0, max(0.0, (step - lower) / float(upper - lower)))

        block_stop = step < lower
        if step < lower:
            bias = -strength
        elif step < median and median > lower:
            progress = (step - lower) / float(median - lower)
            bias = -strength * (1.0 - _smoothstep(progress))
        elif step < q95 and q95 > median:
            progress = (step - median) / float(q95 - median)
            bias = strength * _smoothstep(progress)
        elif step < upper and upper > q95:
            progress = (step - q95) / float(upper - q95)
            bias = strength * (1.0 + _smoothstep(progress))
        else:
            bias = 2.0 * strength

        raw_logit = math.log(probability) - math.log1p(-probability)
        adjusted_logit = min(60.0, max(-60.0, raw_logit + bias))
        adjusted_probability = 1.0 / (1.0 + math.exp(-adjusted_logit))
        return DurationStopDecision(
            adjusted_probability=float(adjusted_probability),
            logit_bias=float(bias),
            block_stop=bool(block_stop),
            force_upper_stop=bool(self.force_upper and step >= upper),
            relative_position=float(relative_position),
        )


@lru_cache(maxsize=16)
def _load_duration_prior_cached(path: str, modified_ns: int) -> QuantileDurationPrior:
    del modified_ns
    return QuantileDurationPrior.load(path)


def load_duration_prior(path: str | Path) -> QuantileDurationPrior:
    resolved = Path(path).expanduser().resolve()
    return _load_duration_prior_cached(str(resolved), resolved.stat().st_mtime_ns)

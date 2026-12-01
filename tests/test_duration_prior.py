import importlib.util
import json
from types import SimpleNamespace

import pytest

from bluemagpie.duration_prior import (
    DurationExample,
    DurationPriorBounds,
    DurationStopPolicy,
    QuantileDurationPrior,
    fit_quantile_duration_prior,
)


def _examples():
    rows = []
    for speech_units in range(1, 13):
        for offset in (-1, 0, 1):
            steps = max(1, round(1.5 * speech_units + offset))
            rows.append(DurationExample.from_text("測" * speech_units + "。", steps))
    return rows


def _prior():
    artifact = fit_quantile_duration_prior(
        _examples(),
        source_role="calibration",
        bucket_width=3,
        min_bucket_count=6,
        min_group_count=6,
        shrinkage_strength=4.0,
        cv_folds=3,
    )
    return artifact, QuantileDurationPrior(artifact)


def test_quantile_prior_is_monotonic_over_speech_units():
    _, prior = _prior()
    previous = {name: 0.0 for name in ("q05", "q50", "q95", "q99")}
    for speech_units in range(1, 25):
        predicted = prior.predict_quantiles("測" * speech_units + "。")
        assert list(predicted.values()) == sorted(predicted.values())
        for name, value in predicted.items():
            assert value >= previous[name]
            previous[name] = value


def test_sparse_bucket_shrinks_toward_global_steps_per_unit():
    rows = [DurationExample.from_text("測" * units, 2 * units) for units in range(1, 9)]
    rows.append(DurationExample.from_text("測" * 12, 120))
    artifact = fit_quantile_duration_prior(
        rows,
        source_role="training",
        bucket_width=4,
        min_bucket_count=8,
        min_group_count=100,
        shrinkage_strength=16.0,
        cv_folds=3,
    )
    sparse = artifact["default_table"]["buckets"][-1]
    raw = sparse["raw_steps_per_unit_quantiles"]["q50"]
    shrunk = sparse["steps_per_unit_quantiles"]["q50"]
    global_value = artifact["global_fallback"]["steps_per_unit_quantiles"]["q50"]

    assert sparse["sample_count"] == 1
    assert sparse["uses_global_shrinkage"] is True
    assert sparse["local_weight"] < 0.1
    assert abs(shrunk - global_value) < abs(raw - global_value)


def test_prior_artifact_is_versioned_hashed_and_cross_validated():
    artifact, _ = _prior()
    assert artifact["version"] == 1
    assert artifact["source"]["role"] == "calibration"
    assert len(artifact["source"]["sha256"]) == 64
    assert artifact["cross_validation"]["sample_count"] == len(_examples())
    assert artifact["cross_validation"]["mean_relative_error"] >= 0.0
    assert artifact["cross_validation"]["p95_relative_error"] >= 0.0


def _policy(*, strength=2.0, force_upper=True):
    return DurationStopPolicy(
        mode="quantile",
        bounds=DurationPriorBounds(
            speech_units=8,
            lower=4,
            median=8,
            q95=12,
            upper=16,
            lower_quantile="q05",
            upper_quantile="q99",
        ),
        hazard_strength=strength,
        force_upper=force_upper,
    )


def test_lower_bound_blocks_high_early_stop_probability():
    decision = _policy().apply(0.99, generated_steps=3)
    assert decision.block_stop is True
    assert decision.force_upper_stop is False


def test_duration_hazard_bias_increases_from_lower_through_q95():
    policy = _policy()
    biases = [policy.apply(0.5, step).logit_bias for step in (4, 6, 8, 10, 12, 14)]
    probabilities = [policy.apply(0.5, step).adjusted_probability for step in (4, 6, 8, 10, 12, 14)]
    assert biases == sorted(biases)
    assert probabilities == sorted(probabilities)
    assert biases[0] < 0.0
    assert biases[2] == pytest.approx(0.0)
    assert biases[4] == pytest.approx(policy.hazard_strength)


def test_q99_upper_bound_forces_stop_when_enabled():
    policy = _policy(force_upper=True)
    assert policy.apply(0.01, 15).force_upper_stop is False
    assert policy.apply(0.01, 16).force_upper_stop is True


def test_disabled_policy_is_probability_equivalent():
    policy = DurationStopPolicy.for_text("這是測試。", mode="off")
    decision = policy.apply(0.731, generated_steps=1)
    assert decision.adjusted_probability == pytest.approx(0.731)
    assert decision.logit_bias == 0.0
    assert decision.block_stop is False
    assert decision.force_upper_stop is False


def test_constant_policy_uses_one_point_five_steps_per_unit():
    policy = DurationStopPolicy.for_text("測試文字。", mode="constant")
    assert policy.bounds is not None
    assert policy.bounds.lower == 6
    assert policy.bounds.lower == policy.bounds.median == policy.bounds.q95 == policy.bounds.upper


def test_duration_head_policy_builds_ordered_soft_window():
    policy = DurationStopPolicy.for_predicted_steps(
        20.0,
        speech_units=12,
        lower_ratio=0.9,
        upper_ratio=1.4,
        hazard_strength=1.5,
    )
    assert policy.mode == "head"
    assert policy.bounds is not None
    assert (
        policy.bounds.lower,
        policy.bounds.median,
        policy.bounds.q95,
        policy.bounds.upper,
    ) == (18, 20, 24, 28)
    assert policy.apply(0.99, 17).block_stop is True
    assert policy.apply(0.01, 28).force_upper_stop is True


@pytest.mark.parametrize(
    ("lower_ratio", "upper_ratio"),
    [(0.0, 1.4), (1.1, 1.4), (0.9, 0.9)],
)
def test_duration_head_policy_rejects_invalid_window(lower_ratio, upper_ratio):
    with pytest.raises(ValueError):
        DurationStopPolicy.for_predicted_steps(
            20.0,
            speech_units=12,
            lower_ratio=lower_ratio,
            upper_ratio=upper_ratio,
        )


def test_duration_head_policy_rejects_non_finite_prediction():
    with pytest.raises(ValueError):
        DurationStopPolicy.for_predicted_steps(float("nan"), speech_units=12)


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_duration_prior", "scripts/build_duration_prior.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_builder_rejects_release_manifest_as_source(tmp_path):
    module = _load_builder()
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"text": "校正文字。", "target_latent_steps": 8}, ensure_ascii=False) + "\n")
    rows = module.read_jsonl(source)

    with pytest.raises(ValueError, match="release evaluation manifest"):
        module.assert_source_is_disjoint(
            source,
            rows,
            forbidden_manifests=[str(source)],
            forbidden_source_hashes=[],
            text_field="text",
        )


def test_builder_rejects_normalized_text_overlap(tmp_path):
    module = _load_builder()
    source = tmp_path / "source.jsonl"
    forbidden = tmp_path / "release.jsonl"
    source.write_text(json.dumps({"text": "測試!!!", "target_latent_steps": 8}, ensure_ascii=False) + "\n")
    forbidden.write_text(json.dumps({"text": "測試!"}, ensure_ascii=False) + "\n")

    with pytest.raises(ValueError, match="overlaps"):
        module.assert_source_is_disjoint(
            source,
            module.read_jsonl(source),
            forbidden_manifests=[str(forbidden)],
            forbidden_source_hashes=[],
            text_field="text",
        )


def test_builder_quantizes_duration_metadata_to_target_latent_steps():
    module = _load_builder()
    args = SimpleNamespace(
        max_samples=0,
        text_field="text",
        target_steps_field="target_latent_steps",
        latent_step_seconds=0.16,
        duration_field="duration",
        audio_field="audio",
        checkpoint="",
        device="cpu",
    )

    examples = module.build_examples(
        args,
        [{"text": "測試。", "duration": 1.61}],
    )

    assert examples[0].target_steps == 11

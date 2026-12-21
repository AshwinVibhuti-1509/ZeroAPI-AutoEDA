"""EDA-079 / EDA-080 / EDA-081 (EDA-M05): Model Evaluation Laboratory presentation-state regressions.

The pure lifecycle policy is tested directly; the end-to-end behaviour is reproduced headlessly with
Streamlit's `AppTest` against the real `app.py` (in-process, no server, no browser, no network).
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from src.dataset_identity import load_sample_with_identity
from src.transformation_engine import TransformationSession
from src.ui_state import (
    M04_DATASET_BOUND_KEYS,
    M04_PLAN_KEYS,
    M04_PRESERVED_KEYS,
    M04_WIDGET_DATASET_KEY,
    lab_widget_key,
    reconcile_lab_widget_state,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _full_state(key: str) -> dict:
    state = {M04_WIDGET_DATASET_KEY: key}
    for k in M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS + M04_PRESERVED_KEYS:
        state[k] = f"value-of-{k}"
    state["unrelated_key"] = 1
    return state


def test_reconcile_first_bind_same_key_and_replacement() -> None:
    state: dict = {"m04_seed": 7}
    assert reconcile_lab_widget_state(state, "fp-A") == ()  # first bind never resets
    assert state[M04_WIDGET_DATASET_KEY] == "fp-A" and state["m04_seed"] == 7

    state = _full_state("fp-A")
    assert reconcile_lab_widget_state(state, "fp-A") == ()  # same-content reload preserved
    assert all(k in state for k in M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS)

    removed = reconcile_lab_widget_state(state, "fp-B")
    assert set(removed) == set(M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS)
    assert all(k not in state for k in removed)
    assert all(state[k] == f"value-of-{k}" for k in M04_PRESERVED_KEYS)
    assert state["unrelated_key"] == 1 and state[M04_WIDGET_DATASET_KEY] == "fp-B"
    with pytest.raises(ValueError):
        reconcile_lab_widget_state(state, "")


def test_scoped_keys_give_new_widget_identity_per_dataset() -> None:
    # EDA-079 (browser finding): a replaced dataset must yield *new* widget keys, because a real
    # browser keeps displaying (and may resend) the value of a widget whose key merely got deleted.
    a, a2, b = (lab_widget_key("m04_target", k) for k in ("fp-A", "fp-A", "fp-B"))
    assert a == a2 and a != b and a.startswith("m04_target@")
    for base in M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS:
        assert lab_widget_key(base, "fp-A") != lab_widget_key(base, "fp-B")
    for bad in M04_PRESERVED_KEYS + ("m04_run_cv", "unrelated"):
        with pytest.raises(ValueError):
            lab_widget_key(bad, "fp-A")
    with pytest.raises(ValueError):
        lab_widget_key("m04_target", "")

    state: dict = {M04_WIDGET_DATASET_KEY: "fp-A", "m04_rf_n": 120, "unrelated": 1}
    for base in M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS:
        state[lab_widget_key(base, "fp-A")] = "old"
    assert reconcile_lab_widget_state(state, "fp-A") == ()
    removed = reconcile_lab_widget_state(state, "fp-B")
    assert set(removed) == set(M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS)
    assert not any("@" in k for k in state)  # no stale scoped keys accumulate
    assert state["m04_rf_n"] == 120 and state["unrelated"] == 1


def test_cleaning_operations_do_not_change_original_identity_key() -> None:
    df, identity = load_sample_with_identity("Metro Housing Market", seed=42)
    session = TransformationSession(df, identity=identity)
    key_before = session.identity.session_key
    state = _full_state(key_before)
    session.apply_operation("drop_duplicates")
    assert session.identity.session_key == key_before
    assert reconcile_lab_widget_state(state, session.identity.session_key) == ()


def test_uploaded_and_sample_identities_have_distinct_keys() -> None:
    from src.dataset_identity import build_in_memory_identity  # noqa: F401  (identity API presence)
    from src.dataset_identity import load_uploaded_with_identity

    csv_bytes = b"a,b,target\n1,x,0\n2,y,1\n3,x,0\n4,y,1\n"
    _, up_identity = load_uploaded_with_identity(csv_bytes, "tiny.csv")
    _, up_identity_again = load_uploaded_with_identity(csv_bytes, "renamed.csv")
    _, sample_identity = load_sample_with_identity("Clinical Biomarkers", seed=42)
    assert up_identity.session_key != sample_identity.session_key
    state = _full_state(sample_identity.session_key)
    assert reconcile_lab_widget_state(state, up_identity.session_key)  # replacement by upload resets
    # Identical upload content keeps the same parsed identity → no reset on re-upload.
    assert up_identity.parsed_fingerprint == up_identity_again.parsed_fingerprint


# --------------------------------------------------------------------------- AppTest (headless app.py)
streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def _open_lab(at):
    at.run()
    at.sidebar.radio[0].set_value("Model Evaluation Laboratory").run()
    assert not at.exception, at.exception
    return at


def _widget(at, key):
    """Find a laboratory widget by its base key; dataset-bound keys are scoped as `base@<scope>`."""
    for coll in (at.selectbox, at.radio, at.multiselect, at.number_input, at.slider, at.checkbox):
        for w in coll:
            wkey = getattr(w, "key", None)
            if wkey == key or (isinstance(wkey, str) and wkey.startswith(key + "@")):
                return w
    raise KeyError(key)


def test_app_dataset_replacement_resets_incompatible_lab_state() -> None:
    at = _open_lab(streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=120))
    assert _widget(at, "m04_task").value == "regression"  # Metro default
    _widget(at, "m04_seed").set_value(7)
    _widget(at, "m04_rf_n").set_value(120)
    at.run()
    assert _widget(at, "m04_seed").value == 7

    # Same-content reload of the already loaded sample preserves intentional state.
    at.sidebar.selectbox[0].set_value("Metro Housing Market")
    at.sidebar.button[0].click().run()
    assert _widget(at, "m04_seed").value == 7
    metro_target_key = _widget(at, "m04_target").key

    with mock.patch("src.model_evaluation._fit_and_predict_single_split") as fit:
        at.sidebar.selectbox[0].set_value("Clinical Biomarkers")
        at.sidebar.button[0].click().run()
        assert not at.exception, at.exception
        fit.assert_not_called()  # replacement never trains
    assert _widget(at, "m04_target").value == "risk_group"
    assert _widget(at, "m04_target").key != metro_target_key  # new widget identity (browser re-renders)
    assert _widget(at, "m04_task").value == "classification"
    feats = _widget(at, "m04_features").value
    assert feats and "patient_id" not in feats and "risk_group" not in feats
    assert set(feats) <= set(at.session_state["df_original"].columns)
    assert _widget(at, "m04_seed").value == 42  # plan settings back to defaults
    assert _widget(at, "m04_rf_n").value == 120  # dataset-agnostic preference preserved
    assert all(m.startswith(("Dummy Classifier", "Logistic", "Random Forest Classifier")) for m in _widget(at, "m04_models").value)
    assert any("A different dataset was loaded" in i.value for i in at.info)
    assert not any("Evaluation plan infeasible" in e.value for e in at.error)


def test_app_holdout_metrics_rendering_and_consultation_counter() -> None:
    import src.model_evaluation as me

    real = me._fit_and_predict_single_split
    calls: list[str] = []

    def counting(*args, **kwargs):
        calls.append(args[3].model_name)
        return real(*args, **kwargs)

    with mock.patch.object(me, "_fit_and_predict_single_split", side_effect=counting):
        at = _open_lab(streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=300))
        assert calls == []  # navigation alone never trains
        at.button(key="m04_run_cv").click().run()
        assert not at.exception, at.exception
        cv_calls = len(calls)
        assert cv_calls == 4 * 5  # 4 models x 5 folds
        ledger = at.session_state["m04_experiment_ledger"]

        def consult_caption() -> str:
            caps = [c.value for c in at.caption if "Session consultations of this reserved holdout" in c.value]
            assert len(caps) == 1
            return caps[0]

        assert "0 attempted" in consult_caption()
        _widget(at, "m04_holdout_model").set_value("Random Forest Regressor")
        at.button(key="m04_run_holdout").click().run()
        assert not at.exception, at.exception
        assert "1 attempted (1 completed, 0 failed)" in consult_caption()  # EDA-081: immediate
        assert len(calls) == cv_calls + 1

        # EDA-080: nested metrics render as JSON, never as mappingproxy text.
        json_vals = [j.value for j in at.json]
        assert json_vals and all("mappingproxy" not in str(v) for v in json_vals)
        assert any('"mae"' in str(v) and '"residual_summary"' in str(v) or '"mae"' in str(v) for v in json_vals)

        at.button(key="m04_run_holdout").click().run()
        assert "2 attempted (2 completed, 0 failed)" in consult_caption()
        assert any("consulted 2 time(s)" in w.value for w in at.warning)
        assert len(calls) == cv_calls + 2

        # Ordinary reruns / navigation do not evaluate again or retrain.
        at.run()
        assert "2 attempted" in consult_caption()
        assert len(calls) == cv_calls + 2
        assert len(ledger.list_experiments()) == 1
        rec = ledger.list_experiments()[0]
        assert len(rec.holdout_evaluations) == 2
        # The authoritative record remains immutable.
        with pytest.raises(TypeError):
            rec.holdout_evaluations[0].metrics["mae"] = 0.0  # type: ignore[index]


def test_app_invalid_holdout_attachment_does_not_inflate_counts() -> None:
    from src.validation import ValidationError

    at = _open_lab(streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=300))
    at.button(key="m04_run_cv").click().run()
    with mock.patch(
        "src.experiment_tracker.ExperimentLedger.attach_holdout_evaluation",
        side_effect=ValidationError("Incompatible holdout evaluation (test)."),
    ):
        at.button(key="m04_run_holdout").click().run()
    assert not at.exception, at.exception
    assert any("Reserved-holdout evaluation was not recorded" in e.value for e in at.error)
    caps = [c.value for c in at.caption if "Session consultations of this reserved holdout" in c.value]
    assert caps and "0 attempted" in caps[0]

import pytest

from src.scoring.attention import (
    ATENT,
    PERICOL,
    SCAZUTA,
    AttentionScorer,
    band,
    penalties,
    ramp,
)


def features(ts, **overrides):
    f = {
        "timestamp": ts,
        "calibrating": False,
        "perclos": 0.05,
        "blink_rate": 15.0,
        "yawn_count": 0,
        "closed_duration": 0.0,
    }
    f.update(overrides)
    return f


def decision(away=None, distracted=False):
    return {"looking_away": away, "distracted": distracted}


def run(scorer, seconds, fps=30.0, start=0.0, dec=None, **overrides):
    result = None
    for i in range(int(seconds * fps)):
        result = scorer.update(features(start + i / fps, **overrides), dec or decision())
    return result


# --- ramp / penalizari ---------------------------------------------------

def test_ramp_both_directions():
    assert ramp(0.08, 0.08, 0.30) == 0.0
    assert ramp(0.19, 0.08, 0.30) == pytest.approx(0.5)
    assert ramp(0.50, 0.08, 0.30) == 1.0
    # descrescator: clipiri prea rare
    assert ramp(10, 10, 5) == 0.0
    assert ramp(5, 10, 5) == 1.0
    assert ramp(15, 10, 5) == 0.0


def test_blink_penalty_both_extremes():
    assert penalties(features(0, blink_rate=15), 0.0)["blink"] == 0.0
    assert penalties(features(0, blink_rate=3), 0.0)["blink"] == 1.0
    assert penalties(features(0, blink_rate=45), 0.0)["blink"] == 1.0


# --- scor ----------------------------------------------------------------

def test_all_normal_is_100():
    r = run(AttentionScorer(), 2.0)
    assert r["score"] == pytest.approx(100.0)
    assert r["band"] == ATENT


def test_high_perclos_loses_its_weight():
    r = run(AttentionScorer(), 1.0, perclos=0.30)
    assert r["score"] == pytest.approx(60.0)
    assert r["lost_points"]["perclos"] == pytest.approx(40.0)
    assert r["band"] == SCAZUTA


def test_head_deviation_uses_time_fraction():
    s = AttentionScorer()
    run(s, 30.0)
    r = run(s, 30.0, start=30.0, dec=decision(away="cap rotit"))
    # 50% din ultimul minut in alta parte -> penalizare maxima pe cap (30 puncte)
    assert r["head_away_fraction"] == pytest.approx(0.5, abs=0.02)
    assert r["lost_points"]["head"] == pytest.approx(30.0, abs=1.5)


def test_microsleep_caps_score():
    r = run(AttentionScorer(), 1.0, closed_duration=2.0)
    assert r["score"] <= 10.0
    assert r["cap"] == "microsomn"
    assert r["band"] == PERICOL


def test_distraction_caps_score():
    r = run(AttentionScorer(), 0.5, dec=decision(away="cap rotit", distracted=True))
    assert r["score"] <= 40.0
    assert r["cap"] == "distras"


def test_drop_is_immediate_rise_is_slow():
    s = AttentionScorer({"smoothing_s": 2.0})
    run(s, 1.0)
    r = s.update(features(1.0, closed_duration=2.0), decision())
    assert r["score"] <= 10.0                       # scade imediat
    r = run(s, 0.5, start=1.0 + 1 / 30)
    assert 10.0 < r["score"] < 50.0                 # urca treptat
    r = run(s, 10.0, start=1.6)
    assert r["score"] == pytest.approx(100.0, abs=1.0)


def test_no_score_during_calibration():
    r = AttentionScorer().update(features(0.0, calibrating=True), decision())
    assert r["score"] is None and r["band"] is None


def test_weights_are_normalized():
    s = AttentionScorer({"weights": {"perclos": 2, "head": 0, "blink": 0, "yawn": 0}})
    assert s.weights["perclos"] == pytest.approx(1.0)
    r = run(s, 1.0, perclos=0.30)
    assert r["score"] == pytest.approx(0.0)


def test_bands():
    assert band(85) == ATENT
    assert band(55) == SCAZUTA
    assert band(20) == PERICOL

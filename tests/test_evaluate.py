"""Statistics and safeguards of the final evaluation (no video, no GPU)."""
import numpy as np
import pandas as pd
import pytest

from evaluate_test import check_reproduces, group_bootstrap, interval, scores


def frame(groups=7, clips=5):
    return pd.DataFrame([(c, g) for c in "AB" for g in range(groups) for _ in range(clips)],
                        columns=["cls", "group"])


def test_bootstrap_keeps_groups_and_classes():
    df = frame()
    w = group_bootstrap(df, n=200)
    assert np.allclose(w.sum(1), 1)
    for (_, _), part in df.groupby(["cls", "group"]):      # a group enters or leaves as a whole
        assert np.allclose(w[:, part.index], w[:, part.index[:1]])
    assert np.allclose(w[:, df.index[df.cls == "A"]].sum(1), 0.5)


def test_group_interval_is_wider_when_errors_share_a_group():
    df = frame()
    hit = np.ones(len(df))
    hit[:5] = 0                                            # a whole group fails
    grouped = interval(group_bootstrap(df), hit)
    single = interval(group_bootstrap(df.assign(group=range(len(df)))), hit)
    assert grouped[1] - grouped[0] > single[1] - single[0]
    assert interval(group_bootstrap(df), np.zeros(len(df))) == [0, 0]   # no difference -> [0, 0]


def test_scores():
    s = scores(np.array(list("AABB")), np.array(list("ABBB")), ["A", "B"])
    assert s["acc"] == 0.75 and s["errors"] == 1
    assert s["per_class"]["A"]["recall"] == 0.5 and s["per_class"]["A"]["precision"] == 1
    assert s["confusion_matrix"] == [[1, 1], [0, 2]]


def test_wrong_weights_stop_before_the_test():
    df = pd.DataFrame({"cls": list("AABB")})
    model = [{"name": "m", "metrics": {"val": {"acc": 1.0}}}]
    check_reproduces(model, {"m": np.array(list("AABA"))}, df)          # one video of tolerance
    with pytest.raises(SystemExit):
        check_reproduces(model, {"m": np.array(list("BBBA"))}, df)

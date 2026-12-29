import pickle
import random

import pytest

import rlog


def test_pickle_sampling_only_limits_long_lists(tmp_path):
    rlog.init("sampled", path=str(tmp_path), pkl_max_samples=3)
    try:
        rlog.addMetrics(
            rlog.ValueMetric("values", metargs=["value"], tb_type="histogram")
        )
        for value in range(100):
            rlog.put(value=value)
        summary = rlog.summarize()
        state = random.getstate()
        rlog.trace(
            step=100, **summary, loss=0.5, short=[0, 1], other=list(range(100, 200))
        )
        assert random.getstate() == state
        assert summary["values"] == list(range(100))
    finally:
        rlog.close()

    with next(tmp_path.glob("*.pkl")).open("rb") as stream:
        frame = pickle.load(stream)
    assert frame["step"] == 100
    assert frame["loss"] == 0.5
    assert frame["short"] == [0, 1]
    assert len(frame["values"]) == 3
    assert frame["values"] == sorted(set(frame["values"]))
    assert set(frame["values"]) <= set(summary["values"])
    assert frame["other"] == [100 + value for value in frame["values"]]


def test_pickle_keeps_all_values_by_default(tmp_path):
    rlog.init("full", path=str(tmp_path))
    try:
        rlog.info("start")
        rlog.trace(step=1, values=list(range(100)))
    finally:
        rlog.close()

    with next(tmp_path.glob("*.pkl")).open("rb") as stream:
        assert pickle.load(stream)["msg"] == "start"
        assert pickle.load(stream)["values"] == list(range(100))


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_sample_limit(tmp_path, limit):
    with pytest.raises(ValueError, match="max_samples"):
        rlog.PickleHandler(tmp_path, max_samples=limit)

"""Trang Máy học thế nào: lịch thi, điểm từng đợt và hình dòng thời gian."""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PAGE = "pages/4_MayHoc.py"


@pytest.fixture(autouse=True)
def dashboard_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("dashboard").resolve()))


@pytest.fixture
def page():
    app = AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=30)
    app.run()
    return ok(app.switch_page(PAGE).run())


def ok(app):
    assert not app.exception and not app.error, [e.value for e in app.exception]
    return app


def text(app):
    return "\n".join(e.value for e in [*app.markdown, *app.caption])


def traces(app):
    return json.loads(app.get("plotly_chart")[0].proto.spec)["data"]


def test_every_round_learns_only_from_the_past():
    from common.exams import rounds

    plan = rounds()
    assert len(plan) == 6
    assert (plan.learn_until < plan.start).all()
    assert ((plan.end - plan.start).dt.days + 1 == 16).all()
    assert plan.iloc[-1].start == pd.Timestamp("2017-07-31")


def test_round_scores_match_the_published_average():
    from common.exams import scores
    from common.ui import read_metrics

    metrics = read_metrics()
    found = scores(metrics)["lightgbm"]
    trial = [v for k, v in found.items() if k != "local_test"]
    assert len(trial) == 5
    published = metrics["models"]["lightgbm"]["cv_5fold_mean_rmsle"]
    assert sum(trial) / 5 == pytest.approx(published, abs=1e-5)


def test_page_shows_rounds_and_rule(page):
    shown = text(page)
    for phrase in (
        "không được lén xem lượng bán của ngày mai",
        "| Đợt 1 | 30/07/2016 | 31/07–15/08/2016 | 0,4393 | — |",
        "| Đợt 5 | 14/07/2017 | 15/07–30/07/2017 | 0,4005 | 0,5212 |",
        "| Kiểm thử | 30/07/2017 | 31/07–15/08/2017 | 0,3858 | 0,6170 |",
        "0,3965",
        "không phải bài thi kín",
        "hơi lạc quan",
    ):
        assert phrase in shown, phrase
    for phrase in ("Hai đường sát nhau", "bài kiểm tra tự động"):
        assert phrase not in shown, phrase


def test_hidden_days_stay_hidden_until_the_last_step(page):
    control = page.button_group[0]
    for step, count in zip(control.options, (1, 1, 2, 3), strict=True):
        page.button_group[0].select(step).run()
        drawn = traces(ok(page))
        assert len(drawn) == count
        # Phần bán thật bên trái không được lấn vào 16 ngày bị che
        assert max(str(x) for x in drawn[0]["x"])[:10] == "2017-07-30"


def test_missing_results_do_not_crash(tmp_path, monkeypatch):
    from common import forecast

    monkeypatch.setattr(forecast, "ARTIFACTS", tmp_path)
    app = AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=30)
    app.run()
    ok(app.switch_page(PAGE).run())
    assert "| Đợt 1 | 30/07/2016 | 31/07–15/08/2016 | — | — |" in text(app)

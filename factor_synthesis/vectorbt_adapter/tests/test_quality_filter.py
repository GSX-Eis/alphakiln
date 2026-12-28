from pathlib import Path

import duckdb
import pandas as pd
import pytest

from factor_synthesis.vectorbt_adapter.quality_filter import apply_pit_quality_filter
from utils.market_db import init_market_db, load_market_db_profile_yaml


def test_pit_quality_filter_requires_only_disclosed_history(tmp_path):
    db = tmp_path / "quality.duckdb"
    profile_yaml = Path(__file__).resolve().parents[3] / "config/markets/cn_equity/database.yaml"
    init_market_db(db, load_market_db_profile_yaml(profile_yaml))
    conn = duckdb.connect(str(db))
    conn.execute(
        """
        create table dividend_quality_financial_events (
          statement_type varchar, stock_code varchar, pub_date date,
          start_date date, end_date date, net_profit double,
          net_operate_cash_flow double, total_liability double, total_assets double
        )
        """
    )
    conn.execute(
        """
        create table dividend_events (
          stock_code varchar, report_date date, implementation_pub_date date,
          bonus_type varchar, bonus_amount_rmb double, bonus_ratio_rmb double
        )
        """
    )
    conn.execute(
        """
        create table valuation_daily (
          stock_code varchar, date date, market_cap double
        )
        """
    )
    conn.execute(
        """
        create table industry_membership (
          stock_code varchar, date date, sw_l1_name varchar
        )
        """
    )
    rows = []
    for period in pd.period_range("2018Q1", "2022Q1", freq="Q"):
        end = period.end_time.date()
        pub = end + pd.Timedelta(days=30)
        rows.append(("income", "000001.XSHE", pub, period.start_time.date(), end, 100.0 * period.quarter, 40.0 * period.quarter, None, None))
        rows.append(("balance", "000001.XSHE", pub, period.start_time.date(), end, None, None, 500.0, 1000.0))
    conn.executemany("insert into dividend_quality_financial_events values (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.executemany(
        "insert into dividend_events values (?, ?, ?, ?, ?, ?)",
        [("000001.XSHE", f"{year}-12-31", f"{year + 1}-06-30", "年度分红", 0.02, 1.0) for year in (2019, 2020, 2021)],
    )
    conn.execute("insert into valuation_daily values ('000001.XSHE', '2022-08-01', 1000.0)")
    conn.execute("insert into industry_membership values ('000001.XSHE', '2022-08-01', '公用事业I')")
    conn.close()

    filtered, diagnostics = apply_pit_quality_filter(
        {"2022-08-01": ["000001.XSHE"]},
        db_path=str(db),
        config={"enabled": True, "min_qualified_count": 1},
    )
    assert filtered["2022-08-01"] == ["000001.XSHE"]
    assert diagnostics["qualified_counts"]["2022-08-01"] == 1

    conn = duckdb.connect(str(db))
    conn.execute(
        "update dividend_events set bonus_ratio_rmb = 0.5 where report_date = '2021-12-31'"
    )
    conn.close()
    filtered, diagnostics = apply_pit_quality_filter(
        {"2022-08-01": ["000001.XSHE"]},
        db_path=str(db),
        config={
            "enabled": True,
            "mode": "dividend_cut_veto",
            "min_comparable_dps_growth": 0.0,
            "min_qualified_count": 0,
        },
    )
    assert filtered["2022-08-01"] == []
    assert diagnostics["veto_counts"]["2022-08-01"] == 1


def create_quality_tables(conn):
    conn.execute("""CREATE TABLE dividend_quality_financial_events (
        statement_type VARCHAR, stock_code VARCHAR, pub_date DATE, start_date DATE, end_date DATE,
        net_profit DOUBLE, net_operate_cash_flow DOUBLE, total_liability DOUBLE, total_assets DOUBLE)""")
    conn.execute("CREATE TABLE valuation_daily(stock_code VARCHAR, date DATE, market_cap DOUBLE)")
    conn.execute("CREATE TABLE industry_membership(stock_code VARCHAR, date DATE, sw_l1_name VARCHAR)")


@pytest.mark.parametrize("future,run", [
    (30., False), (1e6, False), (15., False),
    pytest.param(30., True, marks=pytest.mark.slow, id="runner"),
])
def test_dividend_revision_prefix(tmp_path, future, run, monkeypatch):
    from data_pipeline.loaders.import_dividend_events_duckdb import import_dividend_events
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures, AShareDividendQualityPlugin

    db = tmp_path / "revision.duckdb"
    stock, other = "000001.XSHE", "000002.XSHE"
    day = "2022-06-10"
    cfg = {"enabled": True, "mode": "dividend_cut_veto"}
    with duckdb.connect(str(db)) as conn:
        create_quality_tables(conn)

        def load(years):
            rows = [dict(stock_code=stock, report_date=f"{y}-12-31", implementation_pub_date=pub,
                         a_ex_dividend_date=f"{y+1}-06-25", bonus_ratio_rmb=ratio,
                         bonus_amount_rmb=1., bonus_type="年度分红", company_name="Example",
                         plan_progress=None, a_registration_date=None, a_bonus_date=None,
                         dividend_ratio=0., transfer_ratio=0., bonus_cancel_pub_date=cancel)
                    for y, pub, ratio, cancel in years]
            path = tmp_path / "events.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            import_dividend_events(db, path)

        plugin = AShareDividendQualityPlugin(conn)
        sessions = ["2022-06-02", "2022-06-03", day, "2022-06-18"]
        grid = pd.DataFrame({"instrument_id": stock, "session_id": sessions,
                             "timestamp_utc": pd.to_datetime(sessions, utc=True) + pd.Timedelta(hours=7)})
        feature = "dividend_events.bonus_ratio_rmb"

        def evaluate():
            pools = {d: [stock, other] for d in sessions}
            selected, diagnostics = apply_pit_quality_filter(pools, config=cfg, plugin=plugin)
            aux = AShareAuxFeatures(conn, None).read_aux_features(grid, features=[feature])
            return selected, diagnostics, aux

        def backtest(enabled=True):
            from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
            from utils.trading_calendar import TradingCalendar

            dates = pd.to_datetime(["2022-06-09", day, "2022-06-13", "2022-06-14"])
            calendar = TradingCalendar(dates, dates[0], dates[-1])
            monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **kw: calendar)
            runner = VectorBTBacktestRunner({"top_k_strategy": {
                "quality_filter": dict(cfg, enabled=enabled), "top_k": 1, "score_source": "input_factor",
                "cost_rate": 0., "slippage": 0., "enable_tday_filter": False,
            }}, universe_filter_plugin=plugin)
            scores = pd.DataFrame({stock: 2., other: 1.}, index=dates)
            prices = pd.DataFrame({stock: [100., 100., 100., 106.], other: 100.}, index=dates)
            result = runner.run_backtest(scores, prices, open_df=prices, dynamic_pools={day: [stock, other]},
                                         rebalance_dates=[dates[1]])
            assert "error" not in result
            assert result["portfolio"].assets()[other if enabled else stock].iloc[-1] > 0
            return result["portfolio"].value()

        load([(2019, "2020-06-02", 10, None), (2020, "2021-06-02", 20, None),
              (2021, "2022-06-02", 10, None)])
        before = evaluate()
        if run:
            control = backtest(enabled=False)
            assert control.iloc[-1] / control.iloc[0] - 1 == pytest.approx(.06)
            initial = backtest()
        load([(2021, "2022-06-18", future, None)])
        after = evaluate()
        assert before[0] == after[0] == {d: [stock, other] if d == sessions[0] else [other] for d in sessions}
        assert before[1] == after[1]
        pd.testing.assert_frame_equal(before[2], after[2], check_exact=True)
        assert after[2][feature].tolist() == [20., 10., 10., 10.]
        if run:
            pd.testing.assert_series_equal(initial, backtest(), check_exact=True)
            assert initial.iloc[-1] / initial.iloc[0] - 1 == 0
        load([(2021, "2022-06-18", future, "2022-06-21")])
        selected, _ = apply_pit_quality_filter(
            {d: [stock, other] for d in [day, "2022-06-19", "2022-06-21", "2022-06-22"]},
            plugin=plugin, config=cfg)
        # Adding both 10 and 15 would incorrectly pass the previous year's 20.
        revised = [stock, other] if future >= 20 else [other]
        assert selected == {day: [other], "2022-06-19": revised, "2022-06-21": revised,
                            "2022-06-22": [stock, other]}


@pytest.mark.parametrize("future", [10, 1e6])
def test_dividend_assignment_veto_prefix(tmp_path, future):
    from data_pipeline.loaders.import_dividend_events_duckdb import import_dividend_events
    from utils.jq_ashare_local.aux_features import AShareDividendQualityPlugin

    db = tmp_path / "assignment.duckdb"
    plan = dict(stock_code="S00", report_date="2025-12-31", board_plan_pub_date="2026-01-05",
                bonus_ratio_rmb=10, bonus_amount_rmb=10, bonus_type="年度分红", company_name="Example",
                plan_progress=None, a_registration_date=None, a_bonus_date=None,
                dividend_ratio=0., transfer_ratio=0., source_record_id=100)
    first = dict(plan, board_plan_pub_date=None, implementation_pub_date="2026-01-10",
                 a_ex_dividend_date="2026-02-01", bonus_ratio_rmb=20, source_record_id=101)
    prior = dict(first, report_date="2024-12-31", implementation_pub_date="2025-01-10",
                 a_ex_dividend_date="2025-02-01", bonus_ratio_rmb=25, source_record_id=99)
    path = tmp_path / "events.csv"
    pd.DataFrame([prior, plan, first]).to_csv(path, index=False)
    import_dividend_events(db, path)
    with duckdb.connect(str(db)) as conn:
        create_quality_tables(conn)
        plugin = AShareDividendQualityPlugin(conn)
        cfg = {"enabled": True, "mode": "dividend_cut_veto"}
        pools = {day: ["S00", "B"] for day in ("2026-01-11", "2026-01-12")}
        before = plugin.filter_universe(pools, config=cfg)
        assert before[0] == {day: ["B"] for day in pools}
        pd.DataFrame([dict(plan, implementation_pub_date="2026-01-12", source_record_id=102,
                           a_ex_dividend_date="2026-02-15", bonus_ratio_rmb=future)]).to_csv(path, index=False)
        import_dividend_events(db, path)
        assert plugin.filter_universe(pools, config=cfg) == before
        pools["2026-01-13"] = ["S00", "B"]
        assert plugin.filter_universe(pools, config=cfg)[0] == {**before[0], "2026-01-13": ["S00", "B"]}


def test_nere3478_dividend_yield_3y_average_and_pool_reentry_invariance(tmp_path):
    """Spec-First CE6b (P0-1b) & I4: 3-year mean annual yield == 0.01, selection invariant, pool exit/re-entry clean."""
    from data_pipeline.loaders.import_dividend_events_duckdb import import_dividend_events
    from utils.jq_ashare_local.aux_features import AShareDividendQualityPlugin, _quality_features_for_stock

    db = tmp_path / "yield_reentry.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_quality_tables(conn)
        fin_rows = []
        for stock in ("000001.XSHE", "000002.XSHE"):
            for period in pd.period_range("2019Q1", "2023Q4", freq="Q"):
                end = period.end_time.date()
                pub = end + pd.Timedelta(days=30)
                fin_rows.append(("income", stock, pub, period.start_time.date(), end, 4e8 * (period.quarter / 4.0), 1e8 * (period.quarter / 4.0), None, None))
                fin_rows.append(("balance", stock, pub, period.start_time.date(), end, None, None, 2e9, 6e9))
        conn.executemany("INSERT INTO dividend_quality_financial_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", fin_rows)
        conn.executemany(
            "INSERT INTO valuation_daily VALUES (?, ?, ?)",
            [("000001.XSHE", "2024-05-10", 100.0), ("000002.XSHE", "2024-05-10", 100.0)],
        )
        conn.executemany(
            "INSERT INTO industry_membership VALUES (?, ?, ?)",
            [("000001.XSHE", "2024-05-10", "公用事业I"), ("000002.XSHE", "2024-05-10", "公用事业I")],
        )

        # 3 years * 10,000 (10k RMB) / 100 (100M RMB) => 0.01 annual average yield for 000001.XSHE (0.02 for 000002.XSHE).
        div_rows = []
        for year in (2021, 2022, 2023):
            div_rows.append({
                "stock_code": "000001.XSHE", "report_date": f"{year}-12-31",
                "implementation_pub_date": f"{year + 1}-04-15", "a_ex_dividend_date": f"{year + 1}-04-25",
                "bonus_type": "年度分红", "bonus_amount_rmb": 10000.0, "bonus_ratio_rmb": 1.0,
            })
            div_rows.append({
                "stock_code": "000002.XSHE", "report_date": f"{year}-12-31",
                "implementation_pub_date": f"{year + 1}-04-15", "a_ex_dividend_date": f"{year + 1}-04-25",
                "bonus_type": "年度分红", "bonus_amount_rmb": 20000.0, "bonus_ratio_rmb": 2.0,
            })
        # Add interim + cancelled annual plan on 2023 to confirm no double-counting in quality filter.
        div_rows.append({
            "stock_code": "000001.XSHE", "report_date": "2023-12-31",
            "implementation_pub_date": "2023-09-10", "a_ex_dividend_date": "2023-09-18",
            "bonus_type": "中期分红", "bonus_amount_rmb": 5000.0, "bonus_ratio_rmb": 0.5,
        })
        path = tmp_path / "div.csv"
        pd.DataFrame(div_rows).to_csv(path, index=False)
        import_dividend_events(db, path)

        plugin = AShareDividendQualityPlugin(conn)
        history = plugin.connection
        from utils.jq_ashare_local.aux_features import _read_dividend_quality_history

        hist = _read_dividend_quality_history(history, ["000001.XSHE", "000002.XSHE"], "2024-05-01", "2024-06-01")
        divs = hist["dividends"].copy()
        divs["report_date"] = pd.to_datetime(divs["report_date"])
        divs["comparable_dps"] = pd.to_numeric(divs["bonus_ratio_rmb"]) / 10.0
        fins = hist["financials"].copy()
        for col in ("pub_date", "start_date", "end_date"):
            fins[col] = pd.to_datetime(fins[col])
        vals = hist["valuation"].copy()
        vals["date"] = pd.to_datetime(vals["date"])
        inds = hist["industry"].copy()
        inds["date"] = pd.to_datetime(inds["date"])

        f1 = _quality_features_for_stock(
            pd.Timestamp("2024-05-10"),
            fins.loc[fins.stock_code == "000001.XSHE"],
            divs.loc[divs.stock_code == "000001.XSHE"],
            vals.loc[vals.stock_code == "000001.XSHE"],
            inds.loc[inds.stock_code == "000001.XSHE"],
        )
        assert f1 is not None
        assert f1["dividend_years"] == 3
        assert f1["dividend_yield"] == pytest.approx(0.01)

        # I4 pool exit & re-entry: 000001 exits on day 2 and re-enters on day 3; higher-yield 000002 wins percentile cutoff.
        pools = {
            "2024-05-10": ["000001.XSHE", "000002.XSHE"],
            "2024-05-15": ["000002.XSHE"],
            "2024-05-20": ["000001.XSHE", "000002.XSHE"],
        }
        selected, _ = plugin.filter_universe(
            pools, config={"enabled": True, "min_score_percentile": 0.75, "min_qualified_count": 1},
        )
        assert selected["2024-05-10"] == ["000002.XSHE"]
        assert selected["2024-05-15"] == ["000002.XSHE"]
        assert selected["2024-05-20"] == ["000002.XSHE"]

        # Gate 1 R1 P1-1: observable in-pool -> exit -> re-entry inclusion trajectory for 000001.XSHE.
        selected_reentry, _ = plugin.filter_universe(
            pools, config={"enabled": True, "min_score_percentile": 0.5, "min_qualified_count": 1},
        )
        stock = "000001.XSHE"
        assert [stock in selected_reentry[day] for day in pools] == [True, False, True]

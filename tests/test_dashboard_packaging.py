"""Offline static bundle, SPA hosting and CLI packaging (/ )."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import duckdb
from fastapi.testclient import TestClient
import pytest

from dashboard_test_helpers import (
    create_bar_evaluation_tables,
    insert_cross_section_rows,
    insert_ic_rows,
    insert_quantile_rows,
    insert_run_row,
    insert_split_metrics,
)
from tools.dashboard import app as app_mod, cli as cli_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "tools" / "dashboard" / "static"
MAX_STATIC_BUNDLE_BYTES = int(2.5 * 1024 * 1024)

_URL_RE = re.compile(r"https?://[^\s\"'`<>\\)]+", re.IGNORECASE)
_SCHEME_RELATIVE_RESOURCE_RE = re.compile(
    r"""(?:src|href)\s*=\s*["']\s*//|url\(\s*["']?//|@import\s*["']//""", re.IGNORECASE,
)
_ASSET_REF_RE = re.compile(r"(?:src|href)=\"(\./assets/[^\"]+)\"")

# Static W3C XML namespaces and non-fetched vendor comment/error-decoder strings embedded by React/ECharts/Tailwind.
_ALLOWED_STATIC_URLS: frozenset[str] = frozenset({
    "http://www.w3.org/1998/Math/MathML",
    "http://www.w3.org/1999/xhtml",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/XML/1998/namespace",
    "https://tailwindcss.com",
    "https://github.com/ecomfe/zrender/blob/master/LICENSE.txt",
    "https://reactjs.org/docs/error-decoder.html?invariant=",
})

_CJK_RE = re.compile(
    r"[\u2e80-\u33ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uf900-\ufaff\ufe10-\ufe1f\ufe30-\ufe4f\uff00-\uffef\U00020000-\U000323af]"
)

# Exact built-in ECharts ZH locale dictionary embedded in the bundle (inactive under <html lang="en">).
_ECHARTS_ZH_LOCALE_OBJECT = (
    '{time:{month:["一月","二月","三月","四月","五月","六月","七月","八月","九月","十月","十一月","十二月"],'
    'monthAbbr:["1月","2月","3月","4月","5月","6月","7月","8月","9月","10月","11月","12月"],'
    'dayOfWeek:["星期日","星期一","星期二","星期三","星期四","星期五","星期六"],'
    'dayOfWeekAbbr:["日","一","二","三","四","五","六"]},'
    'legend:{selector:{all:"全选",inverse:"反选"}},'
    'toolbox:{brush:{title:{rect:"矩形选择",polygon:"圈选",lineX:"横向选择",lineY:"纵向选择",keep:"保持选择",clear:"清除选择"}},'
    'dataView:{title:"数据视图",lang:["数据视图","关闭","刷新"]},'
    'dataZoom:{title:{zoom:"区域缩放",back:"区域缩放还原"}},'
    'magicType:{title:{line:"切换为折线图",bar:"切换为柱状图",stack:"切换为堆叠",tiled:"切换为平铺"}},'
    'restore:{title:"还原"},saveAsImage:{title:"保存为图片",lang:["右键另存为图片"]}},'
    'series:{typeNames:{pie:"饼图",bar:"柱状图",line:"折线图",scatter:"散点图",effectScatter:"涟漪散点图",'
    'radar:"雷达图",tree:"树图",treemap:"矩形树图",boxplot:"箱型图",candlestick:"K线图",k:"K线图",'
    'heatmap:"热力图",map:"地图",parallel:"平行坐标图",lines:"线图",graph:"关系图",sankey:"桑基图",'
    'funnel:"漏斗图",gauge:"仪表盘图",pictorialBar:"象形柱图",themeRiver:"主题河流图",sunburst:"旭日图",'
    'custom:"自定义图表",chart:"图表"}},'
    'aria:{general:{withTitle:"这是一个关于“{title}”的图表。",withoutTitle:"这是一个图表，"},'
    'series:{single:{prefix:"",withName:"图表类型是{seriesType}，表示{seriesName}。",withoutName:"图表类型是{seriesType}。"},'
    'multiple:{prefix:"它由{seriesCount}个图表系列组成。",withName:"第{seriesId}个系列是一个表示{seriesName}的{seriesType}，",'
    'withoutName:"第{seriesId}个系列是一个{seriesType}，",separator:{middle:"；",end:"。"}}},'
    'data:{allData:"其数据是——",partialData:"其中，前{displayCnt}项是——",withName:"{name}的数据是{value}",'
    'withoutName:"{value}",separator:{middle:"，",end:""}}}}'
)

# Tightly anchored vendor-only CJK literals in zrender/echarts JS; never skip whole lines/files or HTML/CSS.
_VENDOR_CJK_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(re.escape(_ECHARTS_ZH_LOCALE_OBJECT) + r'(?=;var [A-Za-z_$][\w$]*="ZH")'),
        "",
    ),
    (
        re.compile(
            r'([A-Za-z_$][\w$]*==="middle"\?[A-Za-z_$][\w$]*-=[A-Za-z_$][\w$]*/2:'
            r'[A-Za-z_$][\w$]*==="bottom"&&\([A-Za-z_$][\w$]*-=[A-Za-z_$][\w$]*\),[A-Za-z_$][\w$]*\}'
            r'function [A-Za-z_$][\w$]*\(([A-Za-z_$][\w$]*)\)\{return [A-Za-z_$][\w$]*\()'
            r'"国"'
            r'(,\2\)\}function [A-Za-z_$][\w$]*\([A-Za-z_$][\w$]*,[A-Za-z_$][\w$]*\)\{return typeof )'
        ),
        r'\1""\3',
    ),
    (
        re.compile(
            r'(\.cnCharWidth=([A-Za-z_$][\w$]*)\()'
            r'"国"'
            r'(,([A-Za-z_$][\w$]*)\);var [A-Za-z_$][\w$]*=[A-Za-z_$][\w$]*\.ascCharWidth=\2\("a",\4\);)'
        ),
        r'\1""\3',
    ),
    (
        re.compile(
            r'(\.textStyleModel\.getTextRect\()'
            r'"国"'
            r'(\),[A-Za-z_$][\w$]*=[A-Za-z_$][\w$]*\([A-Za-z_$][\w$]*\.width,[A-Za-z_$][\w$]*\.height\);'
            r'[A-Za-z_$][\w$]*&&\([A-Za-z_$][\w$]*\.handleThumbs=\[\],[A-Za-z_$][\w$]*\.handleLabels=\[\],)'
        ),
        r'\1""\2',
    ),
)


def _strip_vendor_cjk(text: str) -> str:
    for pat, repl in _VENDOR_CJK_SUBS:
        text = pat.sub(repl, text)
    return text


def _find_cjk_in_text(label: str, text: str, *, allow_vendor: bool = False) -> list[str]:
    if allow_vendor:
        text = _strip_vendor_cjk(text)
    return [f"{label}@{m.start()}:{m.group(0)}" for m in _CJK_RE.finditer(text)]




@pytest.fixture(scope="module")
def packaging_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("dash_pkg") / "sample.duckdb"
    identity_hash = "h_pkg_" + "0" * 58
    with duckdb.connect(str(db_path)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(
            conn, identity_hash=identity_hash, factor_id="pkg_alpha", slot_id="slot_pkg",
            data_identity={"db_id": "pkg"}, exclusion_summary={"total_excluded": 0},
            artifacts=dict.fromkeys(("summary", "per_bar_labels", "ic_by_horizon", "quantile_stats"), ("", "")),
            trial_ledger={"method": "holm", "alpha": 0.05, "candidates": []},
        )
        insert_split_metrics(conn, [
            {"identity_hash": identity_hash, "row_index": idx, "split": sp, "split_purged_count": 2,
             "ic": ic, "n_observations": 80, "interval_lower": 0.01, "interval_upper": 0.09,
             "calibration_status": "calibrated_pass", "significance_interpretation_usable": True,
             "p_value": 0.005, "adjusted_p_value": 0.01, "inference_adjusted_p_value": 0.01, "significant": True}
            for idx, (sp, ic) in enumerate((("train", 0.06), ("oos", 0.05)))
        ])
        insert_ic_rows(conn, [{"identity_hash": identity_hash, "row_index": 0, "total_count": 80, "valid_count": 80,
                               "mean_ic": 0.06, "std_ic": 0.04, "icir": 1.5, "positive_ic_ratio": 0.7}])
        insert_quantile_rows(conn, [{"identity_hash": identity_hash, "row_index": q - 1, "quantile": q,
                                     "sample_count": 16, "mean_return_pct": (q - 3) * 0.1, "positive_ratio": 0.6}
                                    for q in range(1, 6)])
        insert_cross_section_rows(conn, identity_hash=identity_hash, values=[0.05] * 6,
                                  total_count=10, valid_count=10, excluded_count=0)
    return db_path


def test_static_bundle_exists_offline_and_under_wheel_budget() -> None:
    index_file = STATIC_DIR / "index.html"
    assert index_file.is_file(), "tools/dashboard/static/index.html must be pre-built"

    index_html = index_file.read_text(encoding="utf-8")
    assert _URL_RE.findall(index_html) == [], f"index.html must not reference external URLs: {_URL_RE.findall(index_html)}"

    asset_refs = _ASSET_REF_RE.findall(index_html)
    assert "AlphaKiln" in index_html
    assert any(ref.endswith(".js") for ref in asset_refs)
    assert any(ref.endswith(".css") for ref in asset_refs)
    for ref in asset_refs:
        assert (STATIC_DIR / ref.removeprefix("./")).is_file(), f"Missing built asset referenced by index.html: {ref}"

    files = {p for p in STATIC_DIR.rglob("*") if p.is_file()}
    # The current Vite build is a single entry JS/CSS pair, with no lazy chunks.
    assert files == {index_file, *(STATIC_DIR / ref.removeprefix("./") for ref in asset_refs)}, (
        "Static directory contains unreferenced/stale build assets"
    )
    total_bytes = sum(p.stat().st_size for p in files)
    assert 0 < total_bytes < MAX_STATIC_BUNDLE_BYTES, (
        f"Static bundle size {total_bytes} bytes must be < {MAX_STATIC_BUNDLE_BYTES} bytes"
    )

    unexpected_urls: list[tuple[str, str]] = []
    for path in files:
        if path.suffix not in {".html", ".js", ".css", ".svg", ".json"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert not _SCHEME_RELATIVE_RESOURCE_RE.search(text), f"Scheme-relative external resource in {path.name}"
        for url in set(_URL_RE.findall(text)):
            if url not in _ALLOWED_STATIC_URLS:
                unexpected_urls.append((str(path.relative_to(STATIC_DIR)), url))
    assert unexpected_urls == [], f"External CDN/font/telemetry URLs detected in static bundle: {unexpected_urls}"


def test_correlation_slash_entry_loads_its_bundle(packaging_db: Path) -> None:
    from urllib.parse import urljoin

    client = TestClient(app_mod.create_app(packaging_db))
    path = "/correlation/?pool=p&analysis_mode=time_series"
    page = client.get(path, follow_redirects=True)
    assert page.status_code == 200
    assert dict(page.url.params) == {"pool": "p", "analysis_mode": "time_series"}
    refs = re.findall(r'(?:src|href)="((?:\./|/)assets/[^"]+)"', page.text)
    assert {Path(ref).suffix for ref in refs} >= {".js", ".css"}
    for ref in refs:
        asset = client.get(urljoin(str(page.url), ref))
        assert asset.status_code == 200, ref
        assert not asset.headers["content-type"].startswith("text/html"), ref


@pytest.mark.parametrize("path", ["/correlation/", "/correlation//", "//evil.com/", "/\\evil.com/", "/other/"])
def test_trailing_slash_redirect_only_targets_correlation(packaging_db: Path, path: str) -> None:
    client = TestClient(app_mod.create_app(packaging_db))
    resp = client.get(path, follow_redirects=False)
    if path.startswith("/correlation"):
        assert resp.status_code == 308 and resp.headers["location"] == "/correlation"
    else:
        assert resp.status_code != 308 and "location" not in resp.headers


def test_prebuilt_spa_and_api_end_to_end_preserve_duckdb_sha256(packaging_db: Path) -> None:
    before_sha = hashlib.sha256(packaging_db.read_bytes()).hexdigest()
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    asset_refs = [ref.removeprefix("./") for ref in _ASSET_REF_RE.findall(index_html)]

    client = TestClient(app_mod.create_app(packaging_db))
    for path in ("/", "/factor-space", "/correlation", "/tearsheet", "/synthesis", "/backtest"):
        resp = client.get(path)
        assert resp.status_code == 200, (path, resp.status_code)
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["content-type"].startswith("text/html")
        assert resp.text == index_html
    for ref in asset_refs:
        resp = client.get(f"/{ref}")
        assert resp.status_code == 200
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.content == (STATIC_DIR / ref).read_bytes()

    resp = client.get("/api/health")
    assert resp.status_code == 200
    health = resp.json()
    json.dumps(health, allow_nan=False)
    assert not any(k.startswith("harness_") for k in health)
    assert health["synthesis_mounted"] is False
    assert health["backtest_mounted"] is False
    assert client.get("/api/harness/overview").status_code == 404
    for path in ("/api/synthesis/runs", "/api/backtest/runs"):
        resp = client.get(path)
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["mounted"] is False
        assert payload["runs"] == [] and payload["total_count"] == 0
        json.dumps(payload, allow_nan=False)

    identity_hash = "h_pkg_" + "0" * 58
    for api_path in (
        "/api/factor-space",
        "/api/factors/correlation",
        f"/api/factors/{identity_hash}/tearsheet",
        f"/api/runs/{identity_hash}/provenance",
    ):
        resp = client.get(api_path)
        assert resp.status_code == 200, (api_path, resp.text)
        json.dumps(resp.json(), allow_nan=False)

    assert hashlib.sha256(packaging_db.read_bytes()).hexdigest() == before_sha
    assert not packaging_db.with_suffix(".duckdb.wal").exists()


def test_cli_check_only_outputs_valid_json_and_preserves_duckdb(packaging_db: Path) -> None:
    before_sha = hashlib.sha256(packaging_db.read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "-m", "tools.dashboard", "--check-only", "--results-db", str(packaging_db)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert payload["db_exists"] is True
    assert payload["static_ready"] is True
    assert payload["run_count"] == 1
    assert hashlib.sha256(packaging_db.read_bytes()).hexdigest() == before_sha


@pytest.fixture(scope="module")
def mounted_roots(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("dash_pkg_mounts")
    synthesis = root / "synthesis"
    backtest = root / "backtest"
    (synthesis / "blend_run").mkdir(parents=True)
    (synthesis / "blend_run" / "summary.json").write_text(json.dumps({
        "run_id": "blend_run", "synthesis_method": "weighted_sum", "blend_weights": {"pkg_alpha": 1.0},
        "train_ic": 0.08, "oos_ic": 0.06,
    }), encoding="utf-8")
    (backtest / "bt_run").mkdir(parents=True)
    (backtest / "bt_run" / "equity_curve.csv").write_text(
        "date,net_return\n2026-01-05,0.01\n2026-01-06,-0.02\n", encoding="utf-8",
    )
    return {"synthesis_dir": synthesis, "backtest_dir": backtest}


def test_all_mounts_cli_and_api_end_to_end_read_only(
    packaging_db: Path, mounted_roots: dict[str, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    def snapshot() -> dict[Path, str]:
        roots = (*mounted_roots.values(), packaging_db.parent)
        return {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for root in roots for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    for suffix in ("-wal", "-shm", ".wal"):
        assert not packaging_db.with_name(packaging_db.name + suffix).exists()

    args = ["--results-db", str(packaging_db), "--check-only"]
    for name, path in mounted_roots.items():
        args.extend(("--" + name.replace("_", "-"), str(path)))
    assert cli_mod.main(args, environ={}) == 0
    preflight = json.loads(capsys.readouterr().out)
    assert preflight == {
        "status": "ok", "db_path": str(packaging_db.resolve()), "host": "127.0.0.1", "port": 8765,
        "static_dir": str(STATIC_DIR.resolve()), "static_ready": True,
        "db_exists": True, "run_count": 1,
        "tables": {"bar_evaluation": True, "daily_legacy": False, "factor_values": False},
        "synthesis_mounted": True, "synthesis_run_count": 1,
        "backtest_mounted": True, "backtest_run_count": 1,
        **{name: str(path.resolve()) for name, path in mounted_roots.items()},
    }
    json.dumps(preflight, allow_nan=False)

    with TestClient(app_mod.create_app(packaging_db, **mounted_roots)) as client:
        def get_json(path: str) -> dict:
            resp = client.get(path)
            assert resp.status_code == 200, (path, resp.text)
            payload = resp.json()
            json.dumps(payload, allow_nan=False)
            return payload

        health = get_json("/api/health")
        for key in ("db_exists", "run_count", "synthesis_mounted", "synthesis_run_count",
                    "backtest_mounted", "backtest_run_count"):
            assert health[key] == preflight[key], key
        assert not any(k.startswith("harness_") for k in health)
        for path, run_id in (("/api/synthesis/runs", "blend_run"), ("/api/backtest/runs", "bt_run")):
            listing = get_json(path)
            assert listing["mounted"] is True and listing["total_count"] == 1
            assert [row["run_id"] for row in listing["runs"]] == [run_id]
        assert get_json("/api/synthesis/blend_run")["synthesis_method"] == "weighted_sum"
        assert get_json("/api/backtest/bt_run")["series"]["equity"] == pytest.approx([1.01, 0.9898])
        for ep in ("overview", "lineage", "coverage", "algorithms"):
            assert client.get(f"/api/harness/{ep}").status_code == 404

    assert snapshot() == before, "Read-only CLI/API changed a mounted file or left a sidecar"
    for suffix in ("-wal", "-shm", ".wal"):
        assert not packaging_db.with_name(packaging_db.name + suffix).exists()




def test_dashboard_ui_and_static_bundle_contain_no_cjk() -> None:
    dashboard_dir = REPO_ROOT / "tools" / "dashboard"
    assert '<html lang="en">' in (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    py_files = sorted(dashboard_dir.glob("*.py"))
    static_files = sorted(
        p for p in STATIC_DIR.rglob("*")
        if p.is_file() and p.suffix in {".html", ".css", ".svg", ".json"}
    )
    assert py_files and static_files
    hits: list[str] = []
    for path in (*py_files, *static_files):
        hits.extend(_find_cjk_in_text(str(path.relative_to(REPO_ROOT)), path.read_text(encoding="utf-8"), allow_vendor=False))
    assert hits == [], f"Unexpected CJK characters in dashboard Python or non-JS static files: {hits[:10]}"


def _setup_fake_dashboard_cjk_tree(tmp_path: Path) -> Path:
    dashboard = tmp_path / "tools/dashboard"
    static = dashboard / "static"
    static.mkdir(parents=True, exist_ok=True)
    (static / "index.html").write_text('<html lang="en">', encoding="utf-8")
    (static / "assets").mkdir(parents=True, exist_ok=True)
    (dashboard / "pool_resolver.py").write_text("LABEL = 'English'", encoding="utf-8")
    return static


@pytest.mark.parametrize(("rel_path", "content"), [
    ("tools/dashboard/static/index.html", '<html lang="en"><p>ui.getTextRect("国")</p>'),
    ("tools/dashboard/static/assets/main.css", """a::after{content:'ui.getTextRect("国")'}"""),
    ("tools/dashboard/static/assets/legend.svg", '<svg xmlns="http://www.w3.org/2000/svg"><text>图例</text></svg>'),
    ("tools/dashboard/static/assets/meta.json", '{"title": "看板说明"}'),
    ("tools/dashboard/pool_resolver.py", 'LABEL = "中文池标签"\n'),
])
def test_static_cjk_non_vendor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_path: str, content: str) -> None:
    static = _setup_fake_dashboard_cjk_tree(tmp_path)
    path = tmp_path / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    monkeypatch.setitem(globals(), "STATIC_DIR", static)
    with pytest.raises(AssertionError, match="Unexpected CJK"):
        test_dashboard_ui_and_static_bundle_contain_no_cjk()






@pytest.mark.parametrize(("text", "allow_vendor"), [
    ("<button>𠮷</button>", False),
    ('LABEL = "𠮷"', False),
    ('const label="𠮷";', True),
])
def test_cjk_supplementary_ideograph(text: str, allow_vendor: bool) -> None:
    assert _find_cjk_in_text("sample", text, allow_vendor=allow_vendor)


@pytest.mark.parametrize(
    ("text", "allow_vendor", "expected_has_hits"),
    [
        ("AlphaKiln — Factor Research Terminal (English only)", False, False),
        ('badge: "参考值"', False, True),
        ("fullwidth punctuation：", False, True),
        ("ㄅ", False, True),
        ("㇀", False, True),
        ("㈠", False, True),
        ("㎡", False, True),
        ("︐", False, True),
        (
            't==="middle"?r-=e/2:t==="bottom"&&(r-=e),r}function a_(r){return Br("国",r)}function si(r,e){return typeof r;'
            'i.cnCharWidth=Br("国",e);var o=i.ascCharWidth=Br("a",e);'
            'd=n.textStyleModel.getTextRect("国"),p=ny(d.width,d.height);s&&(i.handleThumbs=[],i.handleLabels=[],0);'
            f'var KF={_ECHARTS_ZH_LOCALE_OBJECT};var Ed="ZH",w_="EN";',
            True,
            False,
        ),
        (
            f'var KF={_ECHARTS_ZH_LOCALE_OBJECT};var Ed="ZH";var ui={{badge:"参考值"}};',
            True,
            True,
        ),
        ('function label(arg){return translate("国",arg)}', True, True),
        ('ui.getTextRect("国")', True, True),
        ('alert("国")', True, True),
    ],
)
def test_cjk_scanner_boundary_cases(text: str, allow_vendor: bool, expected_has_hits: bool) -> None:
    assert bool(_find_cjk_in_text("sample", text, allow_vendor=allow_vendor)) is expected_has_hits


# Tailwind v4 emits arbitrary `min-[Npx]:` utilities before named ones (`sm:`, `lg:`), so a named rule on the
# same element overrides a wider arbitrary one. Each pair is (narrower rule, wider rule) of one grid; the wider must come later.
_RESPONSIVE_GRID_PAIRS: tuple[tuple[str, str], ...] = (
    ("min-[1024px]:grid-cols-[230px_minmax(0,1fr)]", "min-[1180px]:grid-cols-[230px_minmax(0,1fr)_400px]"),
    ("min-[640px]:grid-cols-2", "min-[1180px]:grid-cols-3"),
)


def _built_css_rule(css: str, utility: str) -> tuple[int, str]:
    """Return (file offset, enclosing `@media(min-width:..)` text) of the rule emitted for a Tailwind utility."""
    selector = "." + re.sub(r"([^A-Za-z0-9_-])", r"\\\1", utility) + "{"
    offset = css.find(selector)
    assert offset >= 0, f"{utility} is missing from the built CSS; rebuild tools/dashboard/static"
    media = css.rfind("@media", 0, offset)
    return offset, css[media : css.find("{", media)] if media >= 0 else ""


@pytest.mark.parametrize(("narrow", "wide"), _RESPONSIVE_GRID_PAIRS)
def test_built_css_orders_wider_grid_rule_after_narrower(narrow: str, wide: str) -> None:
    css_refs = [ref for ref in _ASSET_REF_RE.findall((STATIC_DIR / "index.html").read_text(encoding="utf-8")) if ref.endswith(".css")]
    assert len(css_refs) == 1
    css = (STATIC_DIR / css_refs[0].removeprefix("./")).read_text(encoding="utf-8")
    narrow_at, narrow_media = _built_css_rule(css, narrow)
    wide_at, wide_media = _built_css_rule(css, wide)
    for utility, media in ((narrow, narrow_media), (wide, wide_media)):
        px = re.search(r"min-\[(\d+)px\]", utility)
        assert px and media == f"@media(min-width:{px.group(1)}px)", f"{utility} must sit in its own min-width media query, got {media!r}"
    assert narrow_at < wide_at, f"{wide} is emitted before {narrow}; at >= its breakpoint the narrower rule would win"

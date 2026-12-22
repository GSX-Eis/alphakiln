# Contributing

Reproducible issues and focused pull requests are welcome. Bug reports should include your Python and OS versions, the exact command, expected vs. actual behavior, and a minimal reproduction using synthetic data. Report security issues according to [SECURITY.md](SECURITY.md).

Read [AGENTS.md](AGENTS.md) and the relevant interface docs before making changes. Factor modules are executed, so use trusted code only. Never commit market data, credentials, account details, pre-trained models, research outputs, or personal machine paths. Validate with temporary directories and synthetic inputs without connecting to live accounts.

## Local development & test setup

Use Python 3.11–3.13 (the optional `[qlib]` extra requires Python `<3.13`) in a dedicated virtual environment, matching [CI](.github/workflows/ci.yml):

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
python3 -m pip install -e '.[dev,synthesis,backtest]'
```

Run the fast offline test suite and CLI smoke checks from a writable directory whose output path does not already exist:

```bash
python3 -m pytest -q -m "not slow and not perf_gate and not external_data"
alphakiln daily-demo
alphakiln bar-demo
alphakiln factor-synthesis-demo
```

Physical-copy integration tests in `tests/test_database_copy.py` rely on optional `rsync` and are automatically skipped when `rsync` is not installed.

## Local pre-commit hooks & leak preflight

Enable the repository's local Git hooks before committing or pushing so private paths, credentials, and blocked file types are caught locally:

```bash
git config core.hooksPath .githooks
# Or, inside a linked worktree:
git config --worktree core.hooksPath .githooks
```

You can also run the zero-dependency leak guard manually before opening a PR:

```bash
python3 scripts/public_leak_guard.py --staged --range origin/dev..HEAD --check-commits
python3 scripts/public_leak_guard.py --all-tracked
```

## Pull requests & development workflow

`GSX-Eis/alphakiln` is the single source of development for this project. Open pull requests against the `dev` integration branch (`main` tracks releases).

Changes touching labels, calendars, preprocessing, or model selection must cover error paths and boundary cases and document any behavior changes. Never disable exit-date isolation checks to make tests or examples pass. State which checks passed and any unverified environments in your PR, and update the relevant docs and [CHANGELOG.md](CHANGELOG.md). Cloud execution and full live-account backtesting still require independent verification.

## License

This project is licensed under [Apache-2.0](LICENSE). Contributions submitted for inclusion fall under Section 5 of the Apache-2.0 license, and third-party code must retain its original license and attribution.

---

> **中文摘要**：本仓库 `GSX-Eis/alphakiln` 即唯一开发源头，日常 PR 请以 `dev` 为目标分支。请使用 Python 3.11–3.13（可选 `[qlib]` extra 限 `<3.13`）与 `uv venv --python 3.12 --seed` 创建隔离环境，运行 `python3 -m pip install -e '.[dev,synthesis,backtest]'` 安装完整测试依赖；提交前请启用本机钩子（`git config core.hooksPath .githooks` 或工作树级 `git config --worktree core.hooksPath .githooks`）并运行 `python3 scripts/public_leak_guard.py --staged --range origin/dev..HEAD --check-commits` 做防泄漏预检，再通过 `python3 -m pytest -q -m "not slow and not perf_gate and not external_data"`（`tests/test_database_copy.py` 中的物理复制测试依赖可选 `rsync`，缺少时会自动跳过）及 `alphakiln daily-demo` / `bar-demo` / `factor-synthesis-demo` 验证；提交前请阅读 [AGENTS.md](AGENTS.md)、[SECURITY.md](SECURITY.md) 与 [CHANGELOG.md](CHANGELOG.md)，严禁提交真实行情、凭证或本机路径。

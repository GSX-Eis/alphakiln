"""Offline contracts for explicit JoinQuant builds, using synthetic inputs only."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from targets.jq_cloud._build import compiler_pipeline as builder
from targets.jq_cloud._build.import_inliner import inline_factors_imports




@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / 'sample.py'
    source.write_text('''from utils.factor_base import FactorBase
class ExampleReturn(FactorBase):
    def calculate_factor(self, data):
        prices = data.pivot(index="date", columns="code", values="close")
        return prices.pct_change(fill_method=None)
''')
    requirements = tmp_path / 'requirements.json'
    requirements.write_text(json.dumps({'factors': {'ExampleReturn': {
        'requirements': {'daily': {'min_days': 3, 'fields': ['close']}}
    }}}))
    return source, requirements


def test_private_defaults_stay_legacy(monkeypatch):
    monkeypatch.setattr(builder, 'PUBLIC_RELEASE', False)
    args = builder.parse_cli_args([])
    assert not args.public
    assert args.requirements is None and args.cloud_api_mapping is None
    assert args.factor_files is None and args.factors is None
    assert args.index == '000300.XSHG'


@pytest.mark.parametrize('window', ['50', '77'])
def test_builder_rejects_obsolete_window(inputs, capsys, window):
    source, requirements = inputs
    with pytest.raises(SystemExit) as exc:
        builder.parse_cli_args([
            '--public', '--factor-files', str(source),
            '--requirements', str(requirements), '--window', window,
        ])
    assert exc.value.code == 2
    assert 'unrecognized arguments: --window ' + window in capsys.readouterr().err


def test_builder_help_omits_obsolete_window(capsys):
    with pytest.raises(SystemExit) as exc:
        builder.parse_cli_args(['--help'])
    assert exc.value.code == 0
    assert '--window' not in capsys.readouterr().out


@pytest.mark.parametrize('args', [[], ['--factor-files', 'missing.py']])
def test_public_default_requires_explicit_inputs(monkeypatch, args):
    monkeypatch.setattr(builder, 'PUBLIC_RELEASE', True)
    with pytest.raises(SystemExit):
        builder.parse_cli_args(args)


@pytest.mark.parametrize('mode', [['--freq', 'daily'], ['--single-file'], []])
def test_explicit_bundle_runs_without_repository_discovery(tmp_path, monkeypatch, inputs, mode):
    source, requirements = inputs
    def forbidden(*args, **kwargs):
        pytest.fail('explicit build must not read default inputs')
    monkeypatch.setattr(builder, 'discover_factor_files', forbidden)
    monkeypatch.setattr(builder, 'load_cloud_api_mapping', forbidden)
    out = tmp_path / 'bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--requirements', str(requirements),
        '--index', 'EXAMPLE.INDEX', '--out', str(out), *mode,
    ]) == 0
    if not mode:
        out = tmp_path / 'bundle_daily.py'
    spec = importlib.util.spec_from_file_location('example_bundle', out)
    module = importlib.util.module_from_spec(spec)
    # Generated bundles install compatibility modules; keep this test isolated.
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    spec.loader.exec_module(module)
    assert set(module.FACTOR_REQUIREMENTS['factors']) == {'ExampleReturn'}
    assert module.FACTOR_REQUIRED_WINDOWS == {'ExampleReturn': {'daily': 3}}
    assert module.CLOUD_API_MAPPING == {}
    assert 'utils.data_access_config' not in out.read_text()
    assert 'config/data_access.json' not in out.read_text()
    assert "get_index_stocks('EXAMPLE.INDEX'" in out.read_text()
    def price(security, end_date, count=1, fields=None, **kwargs):
        stocks = security if isinstance(security, list) else [security]
        dates = pd.date_range(end=end_date, periods=count)
        return pd.DataFrame([{'date': day, 'code': stock, 'close': 10.0 + i}
                             for i, day in enumerate(dates) for stock in stocks])
    module.set_external_get_price(price)
    context = SimpleNamespace()
    module.initialize(context)
    result = module.compute_factor_batch(
        {'ExampleReturn': module.ExampleReturn}, module.FACTOR_REQUIREMENTS,
        module.FACTOR_DEPENDENCIES, ['DEMO.A'], '2020-01-03', module.JQFactorAdapter,
        windows=module.FACTOR_REQUIRED_WINDOWS,
    )
    assert result.loc['DEMO.A', 'ExampleReturn'] == pytest.approx(12 / 11 - 1)


def test_missing_or_unknown_inputs_fail(tmp_path, inputs):
    source, requirements = inputs
    with pytest.raises(SystemExit):
        builder.parse_cli_args(['--public', '--factor-files', str(tmp_path/'absent.py'),
                               '--requirements', str(requirements)])
    assert builder.build_jq_strategy_main(['--public', '--factor-files', str(source),
        '--requirements', str(requirements), '--factors', 'Absent']) == 1
    with pytest.raises(FileNotFoundError):
        builder.load_cloud_api_mapping(tmp_path, tmp_path / 'absent.json')


def test_mapping_override_is_explicit(tmp_path):
    mapping = tmp_path / 'mapping.json'
    mapping.write_text('{"get_valuation": {"market_cap": "market_cap"}}')
    assert builder.load_cloud_api_mapping(tmp_path, mapping)['get_valuation']['market_cap'] == 'market_cap'


@pytest.mark.parametrize('failure', ['duplicate_factor_class_in_explicit_files', 'requested_factor_class_missing'])
def test_explicit_class_errors_are_structured_and_do_not_write(tmp_path, inputs, capsys, failure):
    source, requirements = inputs
    files, selection = [str(source)], []
    if failure == 'duplicate_factor_class_in_explicit_files':
        duplicate = tmp_path / 'duplicate.py'
        duplicate.write_text(source.read_text())
        files.append(str(duplicate))
    else:
        selection = ['--factors', 'Absent']
    output = tmp_path / 'bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', *files, '--requirements', str(requirements),
        '--out', str(output), *selection,
    ]) == 1
    captured = capsys.readouterr()
    error = json.loads(captured.err)
    assert error['ok'] is False
    assert error['error']['code'] == failure
    assert error['error']['details']['classes'] == (['Absent'] if selection else ['ExampleReturn'])
    assert 'Traceback' not in captured.err + captured.out
    assert not output.exists()


@pytest.mark.parametrize(
    ('mapping_payload', 'message'),
    [
        (['not-a-mapping'], 'cloud_api_mapping must be a JSON object'),
        ({'get_price': 'close'}, 'cloud_api_mapping.get_price must be a list of non-empty strings'),
        ({'get_valuation': {'market_cap': []}}, 'cloud_api_mapping.get_valuation entries'),
        ({'get_factor_values': None}, 'cloud_api_mapping.get_factor_values must be a list of non-empty strings'),
        ({'get_money_flow': {'net_amount_main': {'field': []}}},
         'cloud_api_mapping.get_money_flow.net_amount_main.field must be a non-empty string'),
        ({'get_money_flow': {'flow20': {'field': 'net_amount_main', 'rolling_days': 20}}},
         'cloud_api_mapping.get_money_flow.flow20.min_periods must be a positive integer when rolling_days is set'),
        ({'get_money_flow': {'flow20': {'field': 'net_amount_main', 'rolling_days': 2, 'min_periods': 3}}},
         'cloud_api_mapping.get_money_flow.flow20.min_periods must not exceed rolling_days'),
    ],
)
def test_invalid_cloud_mapping_fails_before_bundle_write(tmp_path, capsys, inputs, mapping_payload, message):
    source, requirements = inputs
    mapping = tmp_path / 'mapping.json'
    mapping.write_text(json.dumps(mapping_payload))
    out = tmp_path / 'bundle.py'

    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--requirements', str(requirements),
        '--cloud-api-mapping', str(mapping), '--out', str(out),
    ]) == 1

    captured = capsys.readouterr()
    assert message in captured.err
    assert 'Traceback' not in captured.err
    assert not out.exists()


def test_bundle_isolates_module_lambda_bindings_and_preserves_shadows(tmp_path, monkeypatch):
    source_one = tmp_path / 'lambda_one.py'
    source_two = tmp_path / 'lambda_two.py'
    source_three = tmp_path / 'default_one.py'
    source_one.write_text("\n".join([
        'from utils.factor_base import FactorBase',
        'transform = lambda transform: transform + 1',
        'class LambdaOne(FactorBase):',
        '    def calculate_factor(self, data):',
        '        return transform(data.pivot(index="date", columns="code", values="close"))',
    ]))
    source_two.write_text("\n".join([
        'from utils.factor_base import FactorBase',
        'offset = 10',
        'transform = lambda offset: offset * 10',
        'class LambdaTwo(FactorBase):',
        '    def calculate_factor(self, data):',
        '        return transform(data.pivot(index="date", columns="code", values="close"))',
    ]))
    source_three.write_text("\n".join([
        'from utils.factor_base import FactorBase',
        'offset = 10',
        'def transform(values, offset=offset):',
        '    return values + offset',
        'class DefaultOffset(FactorBase):',
        '    def calculate_factor(self, data):',
        '        return transform(data.pivot(index="date", columns="code", values="close"))',
    ]))
    requirements = tmp_path / 'requirements.json'
    requirements.write_text(json.dumps({'factors': {
        'LambdaOne': {'requirements': {'daily': {'min_days': 2, 'fields': ['close']}}},
        'LambdaTwo': {'requirements': {'daily': {'min_days': 2, 'fields': ['close']}}},
        'DefaultOffset': {'requirements': {'daily': {'min_days': 2, 'fields': ['close']}}},
    }}))
    frame = pd.DataFrame({
        'date': pd.date_range('2020-01-02', periods=2),
        'code': ['DEMO.A'] * 2,
        'close': [10.0, 11.0],
    })

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    sources = {
        'LambdaOne': load(source_one, 'source_lambda_one').LambdaOne,
        'LambdaTwo': load(source_two, 'source_lambda_two').LambdaTwo,
        'DefaultOffset': load(source_three, 'source_default_offset').DefaultOffset,
    }
    expected = {name: cls.calculate_factor(None, frame) for name, cls in sources.items()}
    assert [float(expected[name].iloc[-1, 0]) for name in expected] == [12.0, 110.0, 21.0]

    out = tmp_path / 'bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source_one), str(source_two), str(source_three),
        '--requirements', str(requirements), '--single-file', '--out', str(out),
    ]) == 0
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    generated = load(out, 'lambda_bundle')
    actual = {name: getattr(generated, name).calculate_factor(None, frame) for name in expected}
    for name in expected:
        pd.testing.assert_frame_equal(actual[name], expected[name])
    code = out.read_text()
    assert 'LambdaOne_transform' in code
    assert 'LambdaTwo_transform' in code
    assert 'DefaultOffset_transform' in code


@pytest.mark.parametrize(
    ('source', 'message'),
    [
        ('if True:\n    transform = lambda values: values\n',
         'unsupported_module_binding_in_control_flow'),
        ('if True:\n    a, *b = (0, 1, 2)\n',
         'unsupported_module_binding_in_control_flow: a \\(If\\)'),
        ('if True:\n    del missing_var\n',
         'unsupported_module_binding_in_control_flow: missing_var \\(If\\)'),
        ('for item in range(2):\n    pass\n',
         'unsupported_module_binding_in_control_flow: item \\(For\\)'),
        ('for head, *tail in [(1, 2, 3)]:\n    pass\n',
         'unsupported_module_binding_in_control_flow: head \\(For\\)'),
        ('with ctx() as handle:\n    pass\n',
         'unsupported_module_binding_in_control_flow: handle \\(With\\)'),
        ('try:\n    pass\nexcept Exception as err:\n    pass\n',
         'unsupported_module_binding_in_control_flow: err \\(Try\\)'),
        ('offset = 10\nclass Factor:\n    offset = offset\n',
         'unsupported_class_binding_for_namespace_isolation'),
        ('offset = 10\nclass Factor:\n    value = offset\n    offset = 20\n',
         'unsupported_class_binding_for_namespace_isolation'),
        ('offset = 10\nclass Factor:\n    offset += 1\n',
         'unsupported_class_binding_for_namespace_isolation: offset'),
        ('offset = 10\nclass Factor:\n    del offset\n',
         'unsupported_class_binding_for_namespace_isolation: offset'),
        ('offset = 10\nclass Factor:\n    a, *offset = (1, 2, 3)\n',
         'unsupported_class_binding_for_namespace_isolation: offset'),
        ('offset = 10\nclass Factor:\n    val = (offset := 2)\n',
         'unsupported_class_binding_for_namespace_isolation: offset'),
        ('def helper():\n    return 1\nclass Factor:\n    ref = helper\n    def helper(self):\n        return 2\n',
         'unsupported_class_binding_for_namespace_isolation: helper'),
        ('class Helper:\n    VAL = 2\nclass Factor:\n    ref = Helper\n    class Helper:\n        VAL = 5\n',
         'unsupported_class_binding_for_namespace_isolation: Helper'),
        ('EXPRESSION_CODE = "a"\nclass Factor:\n    EXPRESSION_CODE = EXPRESSION_CODE\n',
         'unsupported_class_binding_for_namespace_isolation'),
        ('EXPRESSION_CODE = "a"\nclass Factor:\n    value = EXPRESSION_CODE\n    EXPRESSION_CODE = "b"\n',
         'unsupported_class_binding_for_namespace_isolation'),
    ],
)
def test_namespace_rewriter_rejects_ambiguous_bindings(source, message):
    from targets.jq_cloud._build.ast_rewriter import rename_top_level_functions

    with pytest.raises(ValueError, match=message):
        rename_top_level_functions(source, 'Example')


def test_builder_rejects_control_flow_module_binding_without_traceback(tmp_path, capsys):
    source = tmp_path / 'ambiguous.py'
    source.write_text("\n".join([
        'from utils.factor_base import FactorBase',
        'if True:',
        '    transform = lambda values: values',
        'class AmbiguousFactor(FactorBase):',
        '    def calculate_factor(self, data):',
        '        return transform(data)',
    ]))
    requirements = tmp_path / 'requirements.json'
    requirements.write_text(json.dumps({'factors': {
        'AmbiguousFactor': {'requirements': {'daily': {'min_days': 1, 'fields': ['close']}}},
    }}))
    out = tmp_path / 'bundle.py'

    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--requirements', str(requirements),
        '--single-file', '--out', str(out),
    ]) == 1

    captured = capsys.readouterr()
    assert 'unsupported_module_binding_in_control_flow' in captured.err
    assert 'Traceback' not in captured.err
    assert not out.exists()


def test_inliner_requires_declared_transitive_dependencies(tmp_path):
    factors = tmp_path / 'factors'
    factors.mkdir()
    parent = factors / 'parent.py'
    helper = factors / 'helper.py'
    parent.write_text('from factors.helper import helper\nclass Parent: pass\n')
    helper.write_text('def helper(): return 1\n')
    source = 'from factors.parent import Parent\nclass Child(Parent): pass\n'
    with pytest.raises(ValueError, match='factor_dependency_not_explicit'):
        inline_factors_imports(source, tmp_path, set(), allowed_paths=set())
    with pytest.raises(ValueError, match='factor_dependency_inline_failed'):
        inline_factors_imports(source, tmp_path, set(), allowed_paths={str(parent.resolve())})
    explicit = inline_factors_imports(source, tmp_path, set(),
                allowed_paths={str(parent.resolve()), str(helper.resolve())})
    assert explicit == inline_factors_imports(source, tmp_path, set())
    assert 'def helper' in explicit


def test_adapter_research_adjusts_price_and_volume(monkeypatch):
    from utils import jq_factor_adapter as module
    requests = []
    def price(security, fields, fq, **kwargs):
        requests.append((fields, fq))
        frame = pd.DataFrame({'date': pd.date_range('2020-01-01', periods=3),
                              'code': ['DEMO.A'] * 3})
        for field in fields:
            frame[field] = {'close': [5., 10., 20.], 'volume': [100., 100., 100.],
                            'factor': [.5, .5, 1.]}[field]
        return frame
    monkeypatch.setattr(module, 'EXTERNAL_PIT_MODE', None)
    adapter = module.JQFactorAdapter({}, window=3, pit_mode='research', get_price_func=price)
    result = adapter.fetch_price(['DEMO.A'], '2020-01-03', ['close', 'volume'])
    assert result.close.tolist() == [2.5, 5., 20.]
    assert result.volume.tolist() == [200., 200., 100.]
    assert (['factor'], 'pre') in requests
    assert any(fq is None for _, fq in requests)


def test_adapter_merges_valuation_factor_flow_and_industry(monkeypatch):
    import sys
    from utils import jq_factor_adapter as module
    dates = pd.date_range('2020-01-01', periods=3)
    def price(security, **kwargs):
        return pd.DataFrame({'date': dates, 'code': ['DEMO.A'] * 3, 'close': [10., 11., 12.]})
    def valuation(securities, **kwargs):
        return pd.DataFrame({'day': dates, 'code': ['DEMO.A'] * 3, 'market_cap': [100., 101., 102.]})
    def factors(**kwargs):
        return {'quality': pd.DataFrame({'DEMO.A': [1., 2., 3.]}, index=dates)}
    api = SimpleNamespace(
        get_money_flow=lambda *args, **kwargs: pd.DataFrame({
            'date': dates, 'sec_code': ['DEMO.A'] * 3, 'net_amount_main': [4., 5., 6.]}),
        get_trade_days=lambda **kwargs: dates,
        get_industry=lambda *args, **kwargs: {'DEMO.A': {'sw_l1': {'industry_code': 'DEMO.INDUSTRY'}}},
    )
    monkeypatch.setitem(sys.modules, 'jqdata', api)
    monkeypatch.setattr(module, 'EXTERNAL_GET_VALUATION', valuation)
    monkeypatch.setattr(module, 'EXTERNAL_GET_FACTOR_VALUES', factors)
    monkeypatch.setattr(module, 'EXTERNAL_PIT_MODE', None)
    monkeypatch.setattr(module, 'CLOUD_API_MAPPING', {
        'get_valuation': {'market_cap': 'market_cap'}, 'get_factor_values': ['quality'],
        'get_money_flow': {'net_amount_main': {'field': 'net_amount_main'}},
    })
    adapter = module.JQFactorAdapter({}, window=3, get_price_func=price)
    result = adapter.fetch_price(['DEMO.A'], '2020-01-03',
        ['close', 'market_cap', 'quality', 'net_amount_main', 'sw_l1_code'])
    assert result.shape[0] == 3
    assert result.quality.tolist() == [1., 2., 3.]
    assert result.market_cap.tolist() == [100., 101., 102.]
    assert result.net_amount_main.tolist() == [4., 5., 6.]
    assert result.sw_l1_code.tolist() == ['DEMO.INDUSTRY'] * 3
    with pytest.raises(ValueError, match='factor_input_fields_missing'):
        adapter.fetch_price(['DEMO.A'], '2020-01-03', ['close', 'unknown_field'])


def test_namespace_isolation_preserves_inlined_comprehension_scopes():
    from targets.jq_cloud._build.ast_rewriter import rename_top_level_functions

    source = '''offset = 10
helper = lambda x: x + offset

def calculate():
    values = [helper(offset) for offset in range(3)]
    nested = [[offset + extra for extra in range(2)] for offset in range(2)]
    mapping = {offset: helper(offset) for offset in range(2)}
    unique = {helper(offset) for offset in range(2)}
    delayed = [lambda: offset for offset in range(2)]
    return values, nested, mapping, unique, delayed[0](), offset
'''
    first = rename_top_level_functions(source, 'First')
    second = rename_top_level_functions(source.replace('offset = 10', 'offset = 100'), 'Second')
    namespace = {}
    exec(first + '\n' + second, namespace)
    assert namespace['First_calculate']() == ([10, 11, 12], [[0, 1], [1, 2]], {0: 10, 1: 11}, {10, 11}, 1, 10)
    assert namespace['Second_calculate']()[-1] == 100


def test_namespace_isolation_augassign_delete_starred_and_module_bindings():
    """NERE-3890 (#20/#30 +同源, I5): isolate AugAssign, Delete, Starred, AnnAssign, NamedExpr, and global writes."""
    from targets.jq_cloud._build.ast_rewriter import rename_top_level_functions

    # Spec-First #1: AugAssign + Starred + Delete multi-factor isolation.
    left_src = (
        'x = 1\n'
        'x += 2\n'
        'a, *b = (0, x)\n'
        'del x\n'
        'def read():\n'
        '    return b[0]\n'
    )
    right_src = (
        'a, *b = (0, 5)\n'
        'def read():\n'
        '    return b[0]\n'
    )
    ns: dict = {}
    exec(
        rename_top_level_functions(left_src, 'First')
        + '\n'
        + rename_top_level_functions(right_src, 'Second'),
        ns,
    )
    assert (ns['First_read'](), ns['Second_read']()) == (3, 5)
    assert 'First_x' not in ns
    assert 'x' not in ns and 'b' not in ns

    # Attribute/subscript AugAssign & Delete, annotation-only AnnAssign, NamedExpr, and global-only writes.
    def make_rich(seed: int, delta: int) -> str:
        return f'''state: int
class Box:
    val = {seed}
box = Box()
idx = 0
arr = [{seed}, 99]
box.val += {delta}
arr[idx] += {delta}
ext_sink[idx] += {delta}
total = (walrus := {seed}) + walrus
last_seen = [captured := i + {seed} for i in range(2)]

def init_cache():
    global cache, EXT_SHARED
    cache = {seed} + EXT_SHARED
    return cache

def read_all():
    global state
    state = box.val + arr[idx] + total + captured + init_cache()
    return (box.val, arr[idx], total, captured, state)
'''

    left_rich = make_rich(2, 3)
    right_rich = make_rich(10, 5)

    def run_single(src: str):
        local_ns = {'ext_sink': [0], 'EXT_SHARED': 100}
        exec(src, local_ns)
        return local_ns['read_all'](), local_ns['ext_sink'][0]

    expected_left, expected_ext_left = run_single(left_rich)
    expected_right, expected_ext_right = run_single(right_rich)

    merged_ns = {'ext_sink': [0], 'EXT_SHARED': 100}
    exec(
        rename_top_level_functions(left_rich, 'First')
        + '\n'
        + rename_top_level_functions(right_rich, 'Second'),
        merged_ns,
    )
    assert merged_ns['First_read_all']() == expected_left
    assert merged_ns['Second_read_all']() == expected_right
    assert merged_ns['ext_sink'][0] == expected_ext_left + expected_ext_right
    assert 'state' not in merged_ns and 'cache' not in merged_ns and 'walrus' not in merged_ns


def test_namespace_isolation_internal_classes_and_control_flow_delete(tmp_path, monkeypatch):
    """NERE-3890 (Spec-First #2, I5): isolate duplicate internal Helper classes and control-flow del."""
    from targets.jq_cloud._build.ast_rewriter import rename_top_level_functions

    # Spec-First #2a: duplicate internal class Helper + control-flow del x.
    def make_helper_src(const_val: int) -> str:
        return f'''x = {const_val}
if True:
    del x

def tag(cls):
    cls.TAG = {const_val}
    return cls

@tag
class Helper:
    VALUE = {const_val}

class SubHelper(Helper):
    pass

def read():
    return (SubHelper.VALUE, SubHelper.TAG)
'''

    ns: dict = {}
    exec(
        rename_top_level_functions(make_helper_src(2), 'First')
        + '\n'
        + rename_top_level_functions(make_helper_src(5), 'Second'),
        ns,
    )
    assert (ns['First_read'](), ns['Second_read']()) == ((2, 2), (5, 5))
    assert 'First_x' not in ns and 'Second_x' not in ns
    assert 'Helper' not in ns

    # End-to-end JoinQuant bundle parity with two factors defining identical internal Helper + AugAssign + Starred + if del.
    source_a = tmp_path / 'factor_a.py'
    source_b = tmp_path / 'factor_b.py'
    for path, cls_name, const_val in ((source_a, 'FactorAlpha', 2), (source_b, 'FactorBeta', 5)):
        path.write_text(
            f'''from utils.factor_base import FactorBase
bump = 1
bump += {const_val}
head, *tail = (0, bump)
if True:
    del bump

class Helper:
    OFFSET = {const_val}

class {cls_name}(FactorBase):
    FACTOR_CONTRACT = {{"lookback_sessions": 2, "required_fields": ("close",)}}
    def calculate_factor(self, data):
        return data.pivot(index="date", columns="code", values="close") + Helper.OFFSET + tail[0]
''',
            encoding='utf-8',
        )

    frame = pd.DataFrame({
        'date': pd.date_range('2020-01-02', periods=2),
        'code': ['DEMO.A'] * 2,
        'close': [10.0, 11.0],
    })
    out = tmp_path / 'bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source_a), str(source_b),
        '--single-file', '--out', str(out),
    ]) == 0
    spec = importlib.util.spec_from_file_location('helper_bundle', out)
    module = importlib.util.module_from_spec(spec)
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    spec.loader.exec_module(module)
    alpha_val = float(module.FactorAlpha.calculate_factor(None, frame).iloc[-1, 0])
    beta_val = float(module.FactorBeta.calculate_factor(None, frame).iloc[-1, 0])
    assert (alpha_val, beta_val) == (11.0 + 2 + 3, 11.0 + 5 + 6)
    bundle_text = out.read_text(encoding='utf-8')
    assert 'class _ak_cls_FactorAlpha_Helper' in bundle_text
    assert 'class _ak_cls_FactorBeta_Helper' in bundle_text
    assert 'class FactorAlpha(' in bundle_text and 'class FactorBeta(' in bundle_text


@pytest.mark.parametrize(
    ('case_id', 'src_a', 'src_b', 'entry_names'),
    [
        (
            'internal_cls_vs_public_first_helper',
            'class Helper: VAL = 2\nclass First(FactorBase):\n{c}    def calculate_factor(self, data): return Helper.VAL\n',
            'class First_Helper(FactorBase):\n    VAL = 5\n{c}    def calculate_factor(self, data): return 5\n',
            ('First', 'First_Helper'),
        ),
        (
            'internal_cls_vs_public_ak_cls_name',
            'class Helper: VAL = 2\nclass First(FactorBase):\n{c}    def calculate_factor(self, data): return Helper.VAL\n',
            'class _ak_cls_First_Helper(FactorBase):\n    VAL = 5\n{c}    def calculate_factor(self, data): return 5\n',
            ('First', '_ak_cls_First_Helper'),
        ),
        (
            'helper_fn_vs_public_first_helper',
            'def Helper(): return 2\nclass First(FactorBase):\n{c}    def calculate_factor(self, data): return Helper()\n',
            'class First_Helper(FactorBase):\n{c}    def calculate_factor(self, data): return 5\n',
            ('First', 'First_Helper'),
        ),
        (
            'cross_factor_concatenated_prefix',
            'x_y = 2\nclass First(FactorBase):\n{c}    def calculate_factor(self, data): return x_y\n',
            'y = 5\nclass First_x(FactorBase):\n{c}    def calculate_factor(self, data): return y\n',
            ('First', 'First_x'),
        ),
    ],
)
@pytest.mark.parametrize('reverse', [False, True])
def test_internal_class_cannot_overwrite_public_entry(tmp_path, monkeypatch, case_id, src_a, src_b, entry_names, reverse):
    """NERE-3890 Gate 1 R1/R2 P1-1 (I5): cross-file reserved names prevent generated symbols from colliding with public entries or sibling prefixes."""
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    a, b, out = (tmp_path / f'{s}.py' for s in ('a', 'b', 'bundle'))
    contract = '    FACTOR_CONTRACT = {"lookback_sessions": 2, "required_fields": ("close",)}\n'
    header = 'from utils.factor_base import FactorBase\n'
    a.write_text(header + src_a.format(c=contract))
    b.write_text(header + src_b.format(c=contract))
    files = [str(b), str(a)] if reverse else [str(a), str(b)]
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', *files, '--single-file', '--out', str(out),
    ]) == 0
    ns = {'__name__': 'review_bundle'}
    exec(out.read_text(), ns)
    assert tuple(ns[n].calculate_factor(None, None) for n in entry_names) == (2, 5), case_id


def test_public_entries_in_one_source_share_class_identity(tmp_path, monkeypatch):
    """NERE-3890 Gate 1 R1 P1-2 (I5): co-located FactorBase classes preserve shared class identity."""
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    src, out = tmp_path / 'factors.py', tmp_path / 'bundle.py'
    contract = '    FACTOR_CONTRACT = {"lookback_sessions": 2, "required_fields": ("close",)}\n'
    src.write_text('from utils.factor_base import FactorBase\nclass First(FactorBase):\n'
                   + contract + '    def calculate_factor(self, data): return isinstance(data, Second)\n'
                   + 'class Second(FactorBase):\n' + contract
                   + '    def calculate_factor(self, data): return 5\n')
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(src), '--single-file', '--out', str(out),
    ]) == 0
    ns = {'__name__': 'review_bundle'}
    exec(out.read_text(), ns)
    assert ns['First'].calculate_factor(None, object.__new__(ns['Second']))


@pytest.mark.parametrize(
    ('case_id', 'sources', 'prefixes', 'check'),
    [
        (
            'p1_3_dunder_helper',
            ['def __helper__(): return 2\ndef read(): return __helper__()\n',
             'def __helper__(): return 5\ndef read(): return __helper__()\n'],
            ['First', 'Second'],
            lambda ns: (ns['First_read'](), ns['Second_read']()) == (2, 5),
        ),
        (
            'p1_4_import_augassign',
            ['from math import pi as value\nvalue += 2\ndef read(): return value\n',
             'from math import pi as value\nvalue += 5\ndef read(): return value\n'],
            ['First', 'Second'],
            lambda ns: (
                ns['First_read']() == pytest.approx(3.141592653589793 + 2)
                and ns['Second_read']() == pytest.approx(3.141592653589793 + 5)
                and 'value' not in ns
            ),
        ),
        (
            'p1_5_global_nested_def',
            ['def read():\n    global state\n    def state(): return 3\n    return state()\n',
             'def read():\n    global state\n    class state:\n        VAL = 7\n    return state.VAL\n'],
            ['First', 'Second'],
            lambda ns: (ns['First_read'](), ns['Second_read']()) == (3, 7) and 'state' not in ns,
        ),
        (
            'p1_6_nested_class_shadow',
            ['class Helper: VAL = 2\nclass First:\n    class Helper: VAL = 5\n'
             '    def read(self): return self.Helper.VAL + Helper.VAL\n'],
            ['First'],
            lambda ns: ns['First']().read() == 7,
        ),
    ],
)
def test_namespace_isolation_r1_regressions(case_id, sources, prefixes, check):
    """NERE-3890 Gate 1 R1 P1-3..P1-6 (I5): dunder helpers, import AugAssign, global nested defs, and nested class shadow."""
    from targets.jq_cloud._build.ast_rewriter import rename_top_level_functions

    ns = {}
    exec('\n'.join(rename_top_level_functions(s, p) for s, p in zip(sources, prefixes)), ns)
    assert check(ns), case_id


def test_namespace_isolation_preserves_nested_lexical_scopes():
    """NERE-3890 (Spec-First #3, I5): preserve nonlocal, decorators, defaults, bases, starred comps, and same-line lambdas."""
    from targets.jq_cloud._build.ast_rewriter import rename_top_level_functions

    def make_scope_src(base_val: int) -> str:
        return f'''x = {base_val}
b = 999
rows = [(1, {base_val}, {base_val} + 1)]

def deco(fn):
    def wrapped(*args, **kwargs):
        return ('outer', fn(*args, **kwargs))
    return wrapped

def helper():
    return {base_val}

class Base:
    BASE_VAL = {base_val}

class Child(Base):
    comp_vals = [x for x in range(2)]
    outer_x = x
    def helper(self):
        return helper() + self.BASE_VAL + self.outer_x

@deco
def run_all(x=x):
    def deco(fn):
        return lambda: fn() + 1

    def closure():
        x = 1
        def inner():
            nonlocal x
            x += 2
            return x
        return inner(), x

    @deco
    def local_dec():
        return x

    starred_comp = [b for a, *b in rows]
    pair = (lambda v: v + x, lambda x: x * 3)
    return (x, closure(), local_dec(), starred_comp, pair[0](1), pair[1](4), Child().helper(), Child.comp_vals, b)
'''

    left_src, right_src = make_scope_src(10), make_scope_src(50)
    left_ref, right_ref = {}, {}
    exec(left_src, left_ref)
    exec(right_src, right_ref)
    expected_left = left_ref['run_all']()
    expected_right = right_ref['run_all']()

    merged: dict = {}
    exec(
        rename_top_level_functions(left_src, 'First')
        + '\n'
        + rename_top_level_functions(right_src, 'Second'),
        merged,
    )
    assert merged['First_run_all']() == expected_left
    assert merged['Second_run_all']() == expected_right
    assert (merged['First_x'], merged['Second_x']) == (10, 50)
    assert 'x' not in merged and 'b' not in merged and 'Base' not in merged


@pytest.mark.parametrize(
    ('case_id', 'source_body', 'expected_freq', 'expected_window_key', 'expected_window'),
    [
        (
            'contract_dict_daily',
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close", "factor")}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            'daily', 'min_days', 5,
        ),
        (
            'contract_call_daily_module_ref',
            'from utils.contracts.factor_contract import FactorContract\n'
            'MY_CONTRACT = FactorContract(lookback_sessions=7, required_fields=("close", "volume"))\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = MY_CONTRACT\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            'daily', 'min_days', 7,
        ),
        (
            'contract_call_5m_table_clue',
            'from utils.contracts.factor_contract import FactorContract\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = FactorContract(5)\n'
            '    def _get_raw_data_for_factor(self):\n'
            '        return self._fetch_raw_data(["close", "factor"], table_name="price_data_5m")\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            '5m', 'min_bars', 240,
        ),
        (
            'warmup_sessions_daily',
            'class SynthFactor(FactorBase):\n'
            '    WARMUP_SESSIONS = 6\n'
            '    def _get_raw_data_for_factor(self):\n'
            '        return self._fetch_raw_data(["close", "factor"], table_name="price_data_daily")\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            'daily', 'min_days', 6,
        ),
        (
            'warmup_sessions_5m',
            'class SynthFactor(FactorBase):\n'
            '    DATA_FREQUENCY = "5m"\n'
            '    WARMUP_SESSIONS = 3\n'
            '    REQUIRED_FIELDS = {"close", "factor"}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            '5m', 'min_bars', 144,
        ),
        (
            'required_history_window_daily',
            'class SynthFactor(FactorBase):\n'
            '    REQUIRED_HISTORY_WINDOW = 15\n'
            '    REQUIRED_FIELDS = {"close", "factor"}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            'daily', 'min_days', 15,
        ),
        (
            'required_history_window_5m_no_double_scale',
            'class SynthFactor(FactorBase):\n'
            '    DATA_FREQUENCY = "5m"\n'
            '    REQUIRED_HISTORY_WINDOW = 120\n'
            '    REQUIRED_FIELDS = {"close", "factor"}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            '5m', 'min_bars', 120,
        ),
        (
            'multi_decl_max_5m',
            'class SynthFactor(FactorBase):\n'
            '    DATA_FREQUENCY = "5m"\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 3, "required_fields": ("close", "factor")}\n'
            '    REQUIRED_HISTORY_WINDOW = 200\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            '5m', 'min_bars', 200,
        ),
        (
            'qualified_mod_factor_contract_from',
            'from utils.contracts import factor_contract as mod\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = mod.FactorContract(5, required_fields=("close",))\n',
            'daily', 'min_days', 5,
        ),
        (
            'qualified_mod_factor_contract_import',
            'import utils.contracts.factor_contract as mod\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = mod.FactorContract(5, required_fields=("close",))\n',
            'daily', 'min_days', 5,
        ),
        (
            'aliased_factor_contract_class',
            'from utils.contracts.factor_contract import FactorContract as FC\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = FC(5, required_fields=("close",))\n',
            'daily', 'min_days', 5,
        ),
        (
            'one_minute_alias_bars',
            'class SynthFactor(FactorBase):\n'
            '    DATA_FREQUENCY = "1min"\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close",)}\n',
            '1m', 'min_bars', 1200,
        ),
    ],
)
def test_public_build_without_requirements_derives_from_source_contract(
    tmp_path, monkeypatch, case_id, source_body, expected_freq, expected_window_key, expected_window
):
    """Spec-First #3 (I5): public build omits --requirements and never reads config/factors/requirements.yaml."""
    from targets.jq_cloud._build.virtual_cloud_check import run_check

    source = tmp_path / f'{case_id}.py'
    source.write_text('from utils.factor_base import FactorBase\n' + source_body, encoding='utf-8')
    monkeypatch.setattr(
        builder,
        'load_factor_requirements',
        lambda *_a, **_kw: pytest.fail('build without --requirements must not read requirements.yaml'),
    )
    derived = builder.derive_requirements_from_factor_source(source, 'SynthFactor')
    derived_freq_cfg = derived['factors']['SynthFactor']['requirements'][expected_freq]
    assert derived_freq_cfg[expected_window_key] == expected_window

    out = tmp_path / f'{case_id}_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--single-file', '--out', str(out),
    ]) == 0
    spec = importlib.util.spec_from_file_location(f'bundle_{case_id}', out)
    module = importlib.util.module_from_spec(spec)
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    spec.loader.exec_module(module)
    assert module.FACTOR_REQUIRED_WINDOWS == {'SynthFactor': {expected_freq: expected_window}}
    bundled_cfg = module.FACTOR_REQUIREMENTS['factors']['SynthFactor']['requirements'][expected_freq]
    assert bundled_cfg[expected_window_key] == expected_window
    assert ('min_bars' if expected_freq == 'daily' else 'min_days') not in bundled_cfg
    assert run_check(factor=source, factor_class='SynthFactor', bundle=out)['status'] == 'PASS'


@pytest.mark.parametrize(
    ('case_id', 'source_body'),
    [
        (
            'no_contract',
            'class SynthBad(FactorBase):\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
        ),
        (
            'zero_lookback',
            'class SynthBad(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 0}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
        ),
        (
            'conflict_pit_window',
            'class SynthBad(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5}\n'
            '    pit_window = 10\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
        ),
        (
            'bool_warmup',
            'class SynthBad(FactorBase):\n'
            '    WARMUP_SESSIONS = True\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
        ),
        (
            'non_literal_req_window',
            'class SynthBad(FactorBase):\n'
            '    REQUIRED_HISTORY_WINDOW = int("5")\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
        ),
        (
            'no_fields_only_warmup',
            'class SynthBad(FactorBase):\n'
            '    WARMUP_SESSIONS = 5\n',
        ),
        (
            'unrecognized_expression_no_window',
            'class SynthBad(FactorBase):\n'
            '    DATA_FREQUENCY = "daily"\n'
            '    REQUIRED_FIELDS = ["close"]\n'
            '    EXPRESSION_CODE = "unrecognized(close)"\n',
        ),
    ],
)
def test_public_build_without_requirements_fail_closed_on_missing_or_invalid_contract(
    tmp_path, capsys, case_id, source_body
):
    """Spec-First #4 (I5): missing or invalid factor contracts fail closed with rc=1, no traceback, no output."""
    source = tmp_path / f'{case_id}.py'
    source.write_text('from utils.factor_base import FactorBase\n' + source_body, encoding='utf-8')
    out = tmp_path / f'{case_id}_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--single-file', '--out', str(out),
    ]) == 1
    captured = capsys.readouterr()
    assert 'Traceback' not in captured.err + captured.out
    assert not out.exists()


@pytest.mark.parametrize(
    ('case_id', 'req_payload'),
    [
        ('bool_min_days', {'version': '1.0', 'factors': {'SynthFactor': {'requirements': {'daily': {'min_days': True, 'fields': ['close'], 'slack_ratio': 0.0}}}}}),
        ('zero_min_days', {'version': '1.0', 'factors': {'SynthFactor': {'requirements': {'daily': {'min_days': 0, 'fields': ['close']}}}}}),
        ('wrong_unit_5m', {'version': '1.0', 'factors': {'SynthFactor': {'requirements': {'5m': {'min_days': 5, 'fields': ['close']}}}}}),
        ('bool_slack', {'version': '1.0', 'factors': {'SynthFactor': {'requirements': {'daily': {'min_days': 5, 'slack_ratio': True}}}}}),
        ('unknown_freq', {'version': '1.0', 'factors': {'SynthFactor': {'requirements': {'3m': {'min_bars': 5}}}}}),
        ('conflicting_daily_min_bars', {'version': '2', 'factors': {'SynthFactor': {'requirements': {'daily': {'min_days': 5, 'min_bars': 10, 'fields': ['close']}}}}}),
        ('bool_daily_min_bars', {'version': '2', 'factors': {'SynthFactor': {'requirements': {'daily': {'min_days': 5, 'min_bars': True, 'fields': ['close']}}}}}),
    ],
)
def test_explicit_json_requirements_rejects_invalid_window_in_build_and_virtual_cloud(
    tmp_path, case_id, req_payload
):
    """Gate 1 R1 #5 (I5): explicit JSON requirements strictly validate window types, units, and frequencies."""
    from targets.jq_cloud._build.virtual_cloud_check import run_check

    source = tmp_path / f'{case_id}.py'
    source.write_text(
        'from utils.factor_base import FactorBase\n'
        'class SynthFactor(FactorBase):\n'
        '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close",)}\n',
        encoding='utf-8',
    )
    req, out = tmp_path / f'{case_id}_req.json', tmp_path / f'{case_id}_bundle.py'
    req.write_text(json.dumps(req_payload), encoding='utf-8')
    assert builder.build_jq_strategy_main([
        '--single-file', '--factor-files', str(source), '--requirements', str(req), '--out', str(out),
    ]) == 1
    assert not out.exists()
    assert run_check(factor=source, factor_class='SynthFactor', bundle=source, requirements=req)['status'] == 'FAIL'


def test_explicit_requirements_precedence_and_fallback_to_source_contract(tmp_path, monkeypatch):
    """Spec-First #6: explicit --requirements overrides source contract; absent factors fall back to source."""
    source_a = tmp_path / 'a.py'
    source_a.write_text(
        'from utils.factor_base import FactorBase\n'
        'class FactorA(FactorBase):\n'
        '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close",)}\n'
        '    def calculate_factor(self, data):\n'
        '        return data.pivot(index="date", columns="code", values="close")\n',
        encoding='utf-8',
    )
    source_b = tmp_path / 'b.py'
    source_b.write_text(
        'from utils.factor_base import FactorBase\n'
        'class FactorB(FactorBase):\n'
        '    FACTOR_CONTRACT = {"lookback_sessions": 9, "required_fields": ("close",)}\n'
        '    def calculate_factor(self, data):\n'
        '        return data.pivot(index="date", columns="code", values="close")\n',
        encoding='utf-8',
    )
    req_file = tmp_path / 'explicit.json'
    req_file.write_text(json.dumps({
        'factors': {'FactorA': {'requirements': {'daily': {'min_days': 22, 'fields': ['close']}}}}
    }), encoding='utf-8')
    out = tmp_path / 'bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source_a), str(source_b),
        '--requirements', str(req_file), '--single-file', '--out', str(out),
    ]) == 0
    spec = importlib.util.spec_from_file_location('precedence_bundle', out)
    module = importlib.util.module_from_spec(spec)
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    spec.loader.exec_module(module)
    assert module.FACTOR_REQUIRED_WINDOWS == {'FactorA': {'daily': 22}, 'FactorB': {'daily': 9}}

    # Missing explicit --requirements fails closed without falling back
    out_missing = tmp_path / 'missing_req_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source_a),
        '--requirements', str(tmp_path / 'does_not_exist.yaml'),
        '--single-file', '--out', str(out_missing),
    ]) == 1
    assert not out_missing.exists()


@pytest.mark.parametrize(
    ('case_id', 'source_body', 'expected_days'),
    [
        (
            'post_class_rebind_warmup_and_contract',
            'N = 8\n'
            'class SynthFactor(FactorBase):\n'
            '    WARMUP_SESSIONS = N\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": N, "required_fields": ["close"]}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n'
            'N = 2\n',
            8,
        ),
        (
            'in_class_rebind_after_use',
            'class SynthFactor(FactorBase):\n'
            '    N = 8\n'
            '    WARMUP_SESSIONS = N\n'
            '    N = 2\n'
            '    REQUIRED_FIELDS = ["close"]\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            8,
        ),
        (
            'compiled_symbolic_with_explicit_window',
            'class SynthFactor(FactorBase):\n'
            '    EXPRESSION_CODE = "ts_mean(close, 3)"\n'
            '    PRICE_FIELDS = ["close"]\n'
            '    DATA_FREQUENCY = "daily"\n'
            '    REQUIRED_HISTORY_WINDOW = 10\n'
            '    SYMBOLIC_FACTOR_METADATA = {"data_frequency": DATA_FREQUENCY, "required_history_window": REQUIRED_HISTORY_WINDOW}\n'
            '    def __init__(self, *args, **kwargs):\n'
            '        kwargs.setdefault("data_frequency", self.DATA_FREQUENCY)\n'
            '        super().__init__(*args, **kwargs)\n',
            10,
        ),
    ],
)
def test_ast_contract_scoped_binding_matches_runtime_and_build(
    tmp_path, monkeypatch, case_id, source_body, expected_days
):
    """NERE-3163 CB1/CB2 (I1/I5): pre-class static bindings match runtime, never reading post-class rebinds."""
    from targets.jq_cloud._build.virtual_cloud_check import run_check

    source = tmp_path / f'{case_id}.py'
    source.write_text('from utils.factor_base import FactorBase\n' + source_body, encoding='utf-8')
    # Verify AST matches Python runtime class attribute on SynthFactor
    ns: dict = {}
    exec(compile(source.read_text(encoding='utf-8'), str(source), 'exec'), ns)
    runtime_cls = ns['SynthFactor']
    runtime_expected = max(
        v for v in (
            getattr(runtime_cls, 'WARMUP_SESSIONS', 0),
            (getattr(runtime_cls, 'FACTOR_CONTRACT', None) or {}).get('lookback_sessions', 0),
            getattr(runtime_cls, 'REQUIRED_HISTORY_WINDOW', 0),
        ) if v
    )
    assert runtime_expected == expected_days

    derived = builder.derive_requirements_from_factor_source(source, 'SynthFactor')
    assert derived['factors']['SynthFactor']['requirements']['daily']['min_days'] == expected_days
    out = tmp_path / f'{case_id}_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--single-file', '--out', str(out),
    ]) == 0
    spec = importlib.util.spec_from_file_location(f'scoped_{case_id}', out)
    module = importlib.util.module_from_spec(spec)
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    spec.loader.exec_module(module)
    assert module.FACTOR_REQUIRED_WINDOWS == {'SynthFactor': {'daily': expected_days}}
    assert run_check(factor=source, factor_class='SynthFactor', bundle=out)['status'] == 'PASS'


@pytest.mark.parametrize(
    ('case_id', 'source_body'),
    [
        (
            'cb1_pre_class_if_control_flow',
            'N = 8\nif True:\n    N = 2\n'
            'class SynthBad(FactorBase):\n    WARMUP_SESSIONS = N\n    REQUIRED_FIELDS = ["close"]\n',
        ),
        (
            'cb1_pre_class_del_binding',
            'N = 8\ndel N\n'
            'class SynthBad(FactorBase):\n    WARMUP_SESSIONS = N\n    REQUIRED_FIELDS = ["close"]\n',
        ),
        (
            'cb2_invalid_freq_3m',
            'class SynthBad(FactorBase):\n    DATA_FREQUENCY = "3m"\n'
            '    REQUIRED_HISTORY_WINDOW = 49\n    REQUIRED_FIELDS = ["close"]\n',
        ),
        (
            'cb2_invalid_freq_5mins',
            'class SynthBad(FactorBase):\n    DATA_FREQUENCY = "5mins"\n'
            '    REQUIRED_HISTORY_WINDOW = 49\n    REQUIRED_FIELDS = ["close"]\n',
        ),
        (
            'cb2_invalid_freq_int',
            'class SynthBad(FactorBase):\n    DATA_FREQUENCY = 5\n'
            '    REQUIRED_HISTORY_WINDOW = 49\n    REQUIRED_FIELDS = ["close"]\n',
        ),
        (
            'cb2_invalid_frequency_attr',
            'class SynthBad(FactorBase):\n    FREQUENCY = "3m"\n'
            '    REQUIRED_HISTORY_WINDOW = 49\n    REQUIRED_FIELDS = ["close"]\n',
        ),
        (
            'cb2_invalid_metadata_freq',
            'class SynthBad(FactorBase):\n'
            '    SYMBOLIC_FACTOR_METADATA = {"data_frequency": "3m", "required_history_window": 49}\n'
            '    REQUIRED_FIELDS = ["close"]\n',
        ),
        (
            'cb2_invalid_setdefault_freq',
            'class SynthBad(FactorBase):\n    REQUIRED_HISTORY_WINDOW = 49\n    REQUIRED_FIELDS = ["close"]\n'
            '    def __init__(self, *args, **kwargs):\n'
            '        kwargs.setdefault("data_frequency", "3m")\n        super().__init__(*args, **kwargs)\n',
        ),
        (
            'cb2_invalid_setdefault_masked_by_valid_data_freq',
            'class SynthBad(FactorBase):\n    DATA_FREQUENCY = "daily"\n'
            '    REQUIRED_HISTORY_WINDOW = 49\n    REQUIRED_FIELDS = ["close"]\n'
            '    def __init__(self, *args, **kwargs):\n'
            '        kwargs.setdefault("data_frequency", "3m")\n        super().__init__(*args, **kwargs)\n',
        ),
        (
            'cb2_invalid_metadata_freq_masked_by_valid_data_freq',
            'class SynthBad(FactorBase):\n    DATA_FREQUENCY = "daily"\n'
            '    REQUIRED_HISTORY_WINDOW = 49\n    REQUIRED_FIELDS = ["close"]\n'
            '    SYMBOLIC_FACTOR_METADATA = {"data_frequency": "3m", "required_history_window": 49}\n',
        ),
        (
            'cb2_pure_expression_code_no_explicit_window',
            'class SynthBad(FactorBase):\n    DATA_FREQUENCY = "daily"\n'
            '    REQUIRED_FIELDS = ["close"]\n    EXPRESSION_CODE = "ts_mean(close, 3)"\n',
        ),
        (
            'cb4_non_literal_required_fields',
            'class SynthBad(FactorBase):\n    WARMUP_SESSIONS = 5\n    REQUIRED_FIELDS = get_fields()\n',
        ),
    ],
)
def test_source_contract_fail_closed_on_ambiguous_binding_invalid_freq_and_pure_expr(
    tmp_path, capsys, case_id, source_body
):
    """NERE-3163 CB1/CB2/CB4 (I1/I5): control-flow bindings, invalid explicit freq, pure EXPRESSION_CODE, and non-literal REQUIRED_FIELDS fail closed."""
    source = tmp_path / f'{case_id}.py'
    source.write_text('from utils.factor_base import FactorBase\n' + source_body, encoding='utf-8')
    with pytest.raises(ValueError):
        builder.derive_requirements_from_factor_source(source, 'SynthBad')
    out = tmp_path / f'{case_id}_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--single-file', '--out', str(out),
    ]) == 1
    assert 'Traceback' not in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ('case_id', 'yaml_text'),
    [
        ('target_empty_requirements', 'version: "1.0"\nfactors:\n  SynthFactor:\n    requirements: {}\n'),
        (
            'other_empty_requirements',
            'version: "1.0"\nfactors:\n'
            '  SynthFactor:\n    requirements:\n      daily: {min_days: 5, slack_ratio: 0.0, fields: [close]}\n'
            '  OtherFactor:\n    requirements: {}\n',
        ),
        (
            'blank_field_entry',
            'version: "1.0"\nfactors:\n  SynthFactor:\n    requirements:\n'
            '      daily: {min_days: 5, slack_ratio: 0.0, fields: [""]}\n',
        ),
        (
            'whitespace_field_entry',
            'version: "1.0"\nfactors:\n  SynthFactor:\n    requirements:\n'
            '      daily: {min_days: 5, slack_ratio: 0.0, fields: ["  "]}\n',
        ),
    ],
)
def test_explicit_yaml_requirements_rejects_empty_entries_and_blank_fields(
    tmp_path, capsys, case_id, yaml_text
):
    """NERE-3163 CB3 (I5): explicit YAML fails closed on empty requirements or blank fields before bundle write."""
    from targets.jq_cloud._build.virtual_cloud_check import run_check

    source = tmp_path / f'{case_id}.py'
    source.write_text(
        'from utils.factor_base import FactorBase\n'
        'class SynthFactor(FactorBase):\n'
        '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close",)}\n',
        encoding='utf-8',
    )
    req_yaml = tmp_path / f'{case_id}_req.yaml'
    req_yaml.write_text(yaml_text, encoding='utf-8')
    out = tmp_path / f'{case_id}_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--requirements', str(req_yaml),
        '--single-file', '--out', str(out),
    ]) == 1
    assert 'Traceback' not in capsys.readouterr().err
    assert not out.exists()
    bundle = tmp_path / f'{case_id}_clean_bundle.py'
    bundle.write_text('class SynthFactor(object):\n    pass\n', encoding='utf-8')
    assert run_check(factor=source, factor_class='SynthFactor', bundle=bundle, requirements=req_yaml)['status'] == 'FAIL'


@pytest.mark.parametrize(
    ('case_id', 'files', 'root_src', 'expected_fragments'),
    [
        (
            'spec1_alias_conflict',
            {
                'one.py': 'from math import floor as op\ndef f1(x): return op(x)\n',
                'two.py': 'from math import ceil as op\ndef f2(x): return op(x)\n',
            },
            'from factors.one import f1\nfrom factors.two import f2\ndef run(x): return (f1(x), f2(x))\n',
            ('factor_dependency_binding_conflict: op', 'factors/one.py:1', 'factors/two.py:1'),
        ),
        (
            'spec3_import_vs_def',
            {
                'imp.py': 'from math import floor as foo\ndef use_imp(x): return foo(x)\n',
                'dfn.py': '\ndef foo(x): return x + 10\n',
            },
            'from factors.imp import use_imp\nfrom factors.dfn import foo\n',
            ('factor_dependency_binding_conflict: foo', 'factors/imp.py:1', 'factors/dfn.py:2'),
        ),
        (
            'dotted_import_pkg_vs_alias',
            {
                'u1.py': 'import urllib.parse\ndef q(s): return urllib.parse.quote(s)\n',
                'u2.py': 'import os as urllib\ndef u(): return urllib.name\n',
            },
            'from factors.u1 import q\nfrom factors.u2 import u\n',
            ('factor_dependency_binding_conflict: urllib', 'factors/u1.py:1', 'factors/u2.py:1'),
        ),
        (
            'dotted_import_pkg_vs_def',
            {
                'u1.py': 'import urllib.parse\ndef q(s): return urllib.parse.quote(s)\n',
                'u2.py': 'def urllib(): return 1\n',
            },
            'from factors.u1 import q\nfrom factors.u2 import urllib\n',
            ('factor_dependency_binding_conflict: urllib', 'factors/u1.py:1', 'factors/u2.py:1'),
        ),
        (
            'dep_vs_root_import_conflict',
            {'one.py': 'from math import floor as op\ndef f1(x): return op(x)\n'},
            'from factors.one import f1\nfrom math import ceil as op\n',
            ('factor_dependency_binding_conflict: op', 'factors/one.py:1', '<root>:2'),
        ),
        (
            'reserved_factor_base_alias',
            {},
            'from math import floor as FactorBase\n',
            ('factor_dependency_binding_conflict: FactorBase', '<root>:1', '<bundle_reserved>:0'),
        ),
        (
            'reserved_pd_alias',
            {'bad.py': 'import math as pd\ndef f(): return pd.pi\n'},
            'from factors.bad import f\n',
            ('factor_dependency_binding_conflict: pd', 'factors/bad.py:1', '<bundle_reserved>:0'),
        ),
        (
            'p1_3_nested_global_import_conflict',
            {
                'mod_a.py': 'from math import floor as op\n',
                'mod_b.py': 'def configure():\n    global op\n    from math import ceil as op\n',
            },
            'from factors import mod_a\nfrom factors import mod_b\ndef run():\n    mod_b.configure()\n    return op(1.2)\n',
            ('factor_dependency_binding_conflict: op', 'factors/mod_a.py:1', 'factors/mod_b.py:3'),
        ),
        (
            'p1_4_reserved_strategy_entry_initialize',
            {},
            'from math import floor as initialize\n',
            ('factor_dependency_binding_conflict: initialize', '<root>:1', '<bundle_reserved>:0'),
        ),
        (
            'p1_4_reserved_strategy_entry_handle_data',
            {},
            'from math import floor as handle_data\n',
            ('factor_dependency_binding_conflict: handle_data', '<root>:1', '<bundle_reserved>:0'),
        ),
        (
            'p1_4_reserved_bundle_global_pit_mode',
            {},
            'import math as PIT_MODE\n',
            ('factor_dependency_binding_conflict: PIT_MODE', '<root>:1', '<bundle_reserved>:0'),
        ),
        (
            'factor_symbol_alias_conflict',
            {
                'base.py': 'def a(): return 1\ndef b(): return 2\n',
                'r1.py': 'from factors.base import a as op\n',
                'r2.py': 'from factors.base import b as op\n',
            },
            'from factors.r1 import op\nfrom factors.r2 import op\n',
            ('factor_dependency_binding_conflict: op', 'factors/r1.py:1', 'factors/r2.py:1'),
        ),
        (
            'spec3_wildcard_root',
            {},
            '\nfrom math import *\ndef f(x): return floor(x)\n',
            ('factor_dependency_wildcard_import_unsupported:', '<root>:2', 'from math import *'),
        ),
        (
            'spec3_wildcard_dep',
            {'star.py': 'x = 1\nfrom math import *\n'},
            'from factors.star import x\n',
            ('factor_dependency_wildcard_import_unsupported:', 'factors/star.py:2', 'from math import *'),
        ),
        (
            'cycle_rejected',
            {
                'ca.py': 'from factors.cb import b\ndef a(): return 1\n',
                'cb.py': 'from factors.ca import a\ndef b(): return 2\n',
            },
            'from factors.ca import a\n',
            ('factor_dependency_cycle:', 'factors/ca.py'),
        ),
        (
            'bare_factor_module_ref_rejected',
            {'mod.py': 'def compute(x): return x + 1\n'},
            'import factors.mod as mh\ndef leak(): return mh\n',
            ('factor_dependency_module_ref_unsupported:', '<root>:2'),
        ),
    ],
)
def test_inliner_rejects_binding_conflicts_wildcards_and_cycles(tmp_path, case_id, files, root_src, expected_fragments):
    """NERE-3892 (#31 + D5=A, Spec-First #1/#3, I5): fail closed with exact module:line diagnostics before flattening."""
    fdir = tmp_path / 'factors'
    fdir.mkdir()
    for name, body in files.items():
        path = fdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')
    included: set[str] = set()
    with pytest.raises(ValueError) as exc_info:
        inline_factors_imports(root_src, tmp_path, included)
    msg = str(exc_info.value)
    for fragment in expected_fragments:
        assert fragment in msg, f'{case_id}: missing {fragment!r} in {msg!r}'
    assert included == set(), f'{case_id}: included_paths must stay untouched on failure'


def test_inliner_deduplicates_identical_imports_and_preserves_i5_parity(tmp_path):
    """NERE-3892 (Spec-First #2, I5): identical import origins merge cleanly and match source execution."""
    from targets.jq_cloud._build.import_inliner import _dependency_module_bindings

    fdir = tmp_path / 'factors'
    pkg = fdir / 'pkg'
    pkg.mkdir(parents=True)
    (fdir / 'one.py').write_text(
        'from __future__ import annotations\n'
        'from math import floor as op\n'
        'import urllib.parse\n'
        'def f1(x: float) -> tuple[int, str]:\n'
        '    return op(x), urllib.parse.quote("a b")\n'
        'if __name__ == "__main__":\n'
        '    from math import *\n'
        '    from factors.missing_dev_only import nope\n',
        encoding='utf-8',
    )
    (fdir / 'two.py').write_text(
        'from __future__ import annotations\n'
        'from math import floor as op\n'
        'import urllib.request\n'
        'def f2(x: float) -> tuple[int, bool]:\n'
        '    return op(x) + 10, hasattr(urllib.request, "Request")\n'
        'if "__main__" == __name__:\n'
        '    debug_only = 99\n'
        'else:\n'
        '    INLINED_FLAG = 7\n',
        encoding='utf-8',
    )
    (pkg / '__init__.py').write_text('from .base import base_scale\n', encoding='utf-8')
    (pkg / 'base.py').write_text('def base_scale(x): return x * 2\n', encoding='utf-8')
    (pkg / 'mid.py').write_text(
        'from .base import base_scale as bs\n'
        'def mid_calc(x): return bs(x) + 3\n',
        encoding='utf-8',
    )
    (fdir / 'mod_alias.py').write_text('def bump(x): return x + 5\n', encoding='utf-8')
    source = (
        'from __future__ import annotations\n'
        'DOC = """\nfrom factors.never_exists import fake\n"""\n'
        'import math, utils.dummy_strip, factors.mod_alias as ma\n'
        'from factors.one import (\n    f1,\n)\n'
        'from factors.two import f2, INLINED_FLAG\n'
        'from factors.pkg.mid import mid_calc as mc\n'
        'def run(x):\n'
        '    return (f1(x), f2(x), mc(x), INLINED_FLAG, math.floor(x), ma.bump(x))\n'
        'def shadowed(ma):\n'
        '    return ma.bump(10)\n'
    )
    allowed = {str(p.resolve()) for p in (fdir / 'one.py', fdir / 'two.py', pkg / 'base.py', pkg / 'mid.py', fdir / 'mod_alias.py')}
    out = inline_factors_imports(source, tmp_path, set(), allowed_paths=allowed)
    assert out.startswith('from __future__ import annotations\n')
    assert out.count('from __future__ import') == 1
    assert out.count('from math import floor as op') == 1
    assert 'utils.dummy_strip' not in out
    assert 'debug_only' not in out
    ns: dict = {}
    exec(out, ns)
    assert ns['run'](1.7) == ((1, 'a%20b'), (11, True), 6.4, 7, 1, 6.7)
    assert ns['shadowed'](SimpleNamespace(bump=lambda v: v * 10)) == 100

    bindings = _dependency_module_bindings(
        'from math import floor as op\nimport urllib.parse\n'
        'from utils.factor_base import FactorBase\n'
        'if __name__ == "__main__":\n    main_only = 1\n'
        'def helper(): return op(1.5)\n'
    )
    assert bindings == {'op', 'urllib', 'helper'}


def test_factor_contract_alias_rewrite_is_scope_aware_and_bundle_i5_parity(tmp_path, monkeypatch):
    """NERE-3892 (Spec-First #4, I5): scope-aware FactorContract rewrite preserves parameter/local/comprehension shadows end-to-end."""
    from targets.jq_cloud._build.import_inliner import strip_package_imports

    source_file = tmp_path / 'shadow_contract_factor.py'
    source_file.write_text(
        'from utils.factor_base import FactorBase\n'
        'from utils.contracts.factor_contract import FactorContract as FC\n'
        'from utils.contracts import factor_contract as mod\n'
        '\n'
        'def add_param(values, FC):\n'
        '    return values + FC\n'
        '\n'
        'def add_local(values):\n'
        '    FC = 2.0\n'
        '    return values + FC\n'
        '\n'
        'def comp_sum():\n'
        '    return sum([FC + 1 for FC in [1, 2]])\n'
        '\n'
        'def default_is_contract(FC=FC):\n'
        '    return FC\n'
        '\n'
        'def mod_shadow(mod):\n'
        '    return mod.FactorContract\n'
        '\n'
        'class ShadowContractFactor(FactorBase):\n'
        '    FACTOR_CONTRACT = FC(3, required_fields=("close",))\n'
        '    ALT_CONTRACT = mod.FactorContract(3, required_fields=("close",))\n'
        '    def calculate_factor(self, data):\n'
        '        wide = data.pivot(index="date", columns="code", values="close")\n'
        '        return add_param(add_local(wide), comp_sum())\n',
        encoding='utf-8',
    )
    frame = pd.DataFrame({
        'date': pd.date_range('2020-01-02', periods=3),
        'code': ['DEMO.A'] * 3,
        'close': [10.0, 12.0, 15.0],
    })
    src_spec = importlib.util.spec_from_file_location('src_shadow_contract', source_file)
    src_mod = importlib.util.module_from_spec(src_spec)
    src_spec.loader.exec_module(src_mod)
    expected = src_mod.ShadowContractFactor.calculate_factor(None, frame)

    stripped = strip_package_imports(source_file.read_text(encoding='utf-8'))
    assert 'return values + FC' in stripped
    assert 'return mod.FactorContract' in stripped
    assert 'FACTOR_CONTRACT = FactorContract(3' in stripped
    assert 'ALT_CONTRACT = FactorContract(3' in stripped
    assert 'def default_is_contract(FC=FactorContract):' in stripped

    out = tmp_path / 'shadow_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source_file), '--single-file', '--out', str(out),
    ]) == 0
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    out_spec = importlib.util.spec_from_file_location('bundle_shadow_contract', out)
    out_mod = importlib.util.module_from_spec(out_spec)
    out_spec.loader.exec_module(out_mod)
    actual = out_mod.ShadowContractFactor.calculate_factor(None, frame)
    pd.testing.assert_frame_equal(actual, expected)
    assert out_mod.ShadowContractFactor_default_is_contract() is out_mod.FactorContract
    assert out_mod.ShadowContractFactor_mod_shadow(SimpleNamespace(FactorContract=77)) == 77


@pytest.mark.parametrize(
    ('case_id', 'src', 'expected'),
    [
        (
            'rebind_none',
            'from math import floor as op\nop = None\nfrom math import floor as op\nresult = op(3.9)\n',
            3,
        ),
        (
            'del_reimport',
            'from math import floor as op\ndel op\nfrom math import floor as op\nresult = op(4.9)\n',
            4,
        ),
        (
            'global_wipe_reimport',
            'from math import floor as op\ndef wipe():\n    global op\n    op = None\nwipe()\nfrom math import floor as op\nresult = op(5.9)\n',
            5,
        ),
        (
            'class_global_rebind_reimport',
            'from math import floor as op\nclass Config:\n    global op\n    op = round\nfrom math import floor as op\nresult = op(1.8)\n',
            1,
        ),
        (
            'class_global_import_reimport',
            'from math import floor as op\nclass Config:\n    global op\n    from math import ceil as op\nfrom math import floor as op\nresult = op(1.8)\n',
            1,
        ),
        (
            'class_globals_dict_reimport',
            'from math import floor as op\nclass Config:\n    globals()["op"] = round\nfrom math import floor as op\nresult = op(1.8)\n',
            1,
        ),
    ],
)
def test_inliner_preserves_reimport_after_rebinding(tmp_path, case_id, src, expected):
    """NERE-3892 Gate 1 R1 P1-1 (I5): deduplication invalidates mutated bindings so subsequent re-imports execute."""
    out = inline_factors_imports(src, tmp_path, set())
    ns: dict = {}
    exec(out, ns)
    assert ns['result'] == expected, case_id


@pytest.mark.parametrize(
    ('case_id', 'src', 'call_arg', 'expected'),
    [
        (
            'module_alias_param_shadow',
            'import factors.helper as alias\ndef run(bump):\n    return alias.bump(2)\n',
            99,
            3,
        ),
        (
            'function_local_module_import',
            'def run(bump):\n    import factors.helper as alias\n    return alias.bump(2)\n',
            99,
            3,
        ),
        (
            'function_local_from_import_shadow',
            'def run(bump):\n    from factors.helper import bump\n    return bump(2)\n',
            99,
            3,
        ),
        (
            'function_local_from_alias_shadow',
            'def run(bump):\n    from factors.helper import bump as b\n    return b(bump)\n',
            10,
            11,
        ),
    ],
)
def test_inliner_preserves_lexical_import_identity(tmp_path, case_id, src, call_arg, expected):
    """NERE-3892 Gate 1 R1 P1-2 (I5): stripped factor-module aliases and local imports never get captured by shadowed parameters."""
    (tmp_path / 'factors').mkdir()
    (tmp_path / 'factors' / 'helper.py').write_text('def bump(x):\n    return x + 1\n', encoding='utf-8')
    out = inline_factors_imports(src, tmp_path, set())
    ns: dict = {}
    exec(out, ns)
    assert ns['run'](call_arg) == expected, case_id


def test_strip_package_imports_preserves_factor_contract_when_target_name_shadowed(tmp_path, monkeypatch):
    """NERE-3892 Gate 1 R1 P1-2 (I5): FactorContract alias survives parameter shadowing in standalone strip and full bundle build."""
    from targets.jq_cloud._build.import_inliner import strip_package_imports

    src = (
        'from utils.contracts.factor_contract import FactorContract as FC\n'
        'def run(FactorContract):\n'
        '    return FC(5)\n'
    )
    ns = {'FactorContract': lambda n: f'runtime-contract-{n}'}
    exec(strip_package_imports(src), ns)
    assert ns['run'](lambda n: 'shadowed') == 'runtime-contract-5'

    factor_file = tmp_path / 'fc_shadow_target.py'
    factor_file.write_text(
        'from utils.factor_base import FactorBase\n'
        'from utils.contracts.factor_contract import FactorContract as FC\n'
        'class ShadowTargetFactor(FactorBase):\n'
        '    FACTOR_CONTRACT = FC(5, required_fields=("close",))\n'
        '    def make_contract(self, FactorContract):\n'
        '        return FC(lookback_sessions=5, required_fields=("close",))\n'
        '    def calculate_factor(self, data):\n'
        '        return data.pivot(index="date", columns="code", values="close")\n',
        encoding='utf-8',
    )
    out = tmp_path / 'fc_shadow_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(factor_file), '--single-file', '--out', str(out),
    ]) == 0
    import sys
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    spec = importlib.util.spec_from_file_location('bundle_fc_shadow_target', out)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    inst = object.__new__(mod.ShadowTargetFactor)
    built = inst.make_contract(lambda **kw: 'shadowed')
    assert built.lookback_sessions == 5


@pytest.mark.parametrize(
    ('case_id', 'class_body', 'check'),
    [
        (
            'class_ordinary_import_shadows_module_contract_alias',
            '    FACTOR_CONTRACT = FC(3, required_fields=("close",))\n'
            '    import math as FC\n'
            '    FLOOR = FC.floor(1.7)\n'
            '    def calculate_factor(self, data): return self.FLOOR\n',
            lambda ns: ns['ReviewFactor'].FLOOR == 1 and ns['ReviewFactor'].FACTOR_CONTRACT.lookback_sessions == 3,
        ),
        (
            'class_ordinary_import_before_stripped_contract_alias',
            '    import math as FC\n'
            '    FLOOR = FC.floor(2.9)\n'
            '    from utils.contracts.factor_contract import FactorContract as FC\n'
            '    FACTOR_CONTRACT = FC(4, required_fields=("close",))\n'
            '    def calculate_factor(self, data): return self.FLOOR\n',
            lambda ns: ns['ReviewFactor'].FLOOR == 2 and ns['ReviewFactor'].FACTOR_CONTRACT.lookback_sessions == 4,
        ),
    ],
)
def test_class_import_shadows_module_contract_alias(tmp_path, monkeypatch, case_id, class_body, check):
    """NERE-3892 Gate 1 R2 P1 (I5): retained class-body imports shadow module aliases in statement order."""
    import sys

    source = tmp_path / f'{case_id}.py'
    source.write_text(
        'from utils.factor_base import FactorBase\n'
        'from utils.contracts.factor_contract import FactorContract as FC\n'
        'class ReviewFactor(FactorBase):\n'
        + class_body,
        encoding='utf-8',
    )
    out = tmp_path / f'{case_id}_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--single-file', '--out', str(out),
    ]) == 0
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    ns = {'__name__': f'review_bundle_{case_id}'}
    exec(out.read_text(encoding='utf-8'), ns)
    assert check(ns), case_id


def test_cli_preserves_reimport_after_class_body_global_rebind(tmp_path, monkeypatch):
    """NERE-3977 CB1 (I5): public CLI preserves re-import after immediate class-body global rebinding."""
    import sys

    source = tmp_path / 'reimport_class_global.py'
    source.write_text(
        'from math import floor as op\n'
        'from utils.factor_base import FactorBase\n'
        'class Config:\n'
        '    global op\n'
        '    op = round\n'
        'from math import floor as op\n'
        'class ReimportFactor(FactorBase):\n'
        '    FACTOR_CONTRACT = {"lookback_sessions": 2, "required_fields": ("close",)}\n'
        '    def calculate_factor(self, data):\n'
        '        return op(1.8)\n',
        encoding='utf-8',
    )
    out = tmp_path / 'reimport_class_global_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(source), '--single-file', '--out', str(out),
    ]) == 0
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    ns = {'__name__': 'reimport_class_global_bundle'}
    exec(out.read_text(encoding='utf-8'), ns)
    assert ns['ReimportFactor'].calculate_factor(None, None) == 1


def test_bundle_cross_factor_import_alias_conflict_and_same_origin_parity(tmp_path, monkeypatch, capsys):
    """NERE-3977 CB2 (I5): multi-factor bundle rejects conflicting cross-factor import aliases and allows same-origin aliases."""
    import sys
    from targets.jq_cloud._build.compiler_pipeline import (
        compile_single_file_strategy,
        lift_minimal_factor_base,
        render_single_file_strategy,
        select_and_prepare_factors,
    )

    fa, fb = tmp_path / 'fa.py', tmp_path / 'fb.py'
    contract = '    FACTOR_CONTRACT = {"lookback_sessions": 2, "required_fields": ("close",)}\n'
    fa.write_text(
        'from math import floor as op\nfrom utils.factor_base import FactorBase\n'
        'class FA(FactorBase):\n' + contract + '    def calculate_factor(self, data): return op(1.25)\n',
        encoding='utf-8',
    )
    fb.write_text(
        'from math import ceil as op\nfrom utils.factor_base import FactorBase\n'
        'class FB(FactorBase):\n' + contract + '    def calculate_factor(self, data): return op(1.25)\n',
        encoding='utf-8',
    )
    specs = [
        {'class_name': 'FA', 'module_file': str(fa), 'dependencies': set()},
        {'class_name': 'FB', 'module_file': str(fb), 'dependencies': set()},
    ]
    with pytest.raises(ValueError, match='factor_dependency_binding_conflict'):
        chosen = select_and_prepare_factors(specs, ['FA', 'FB'])
        ctx = {
            'version': '1.0', 'factor_base_code': lift_minimal_factor_base(),
            'factor_blocks': [c['code'] for c in chosen], 'dependencies': {},
            'default_factor': 'FA', 'freq': 'daily', 'window': 5,
        }
        compile_single_file_strategy(ctx, chosen, {})

    out_conflict = tmp_path / 'conflict_bundle.py'
    rc = builder.build_jq_strategy_main([
        '--public', '--factor-files', str(fa), str(fb), '--single-file', '--out', str(out_conflict),
    ])
    assert rc == 1
    assert not out_conflict.exists()
    assert 'factor_dependency_binding_conflict' in capsys.readouterr().err

    # Defense-in-depth: render_single_file_strategy also rejects direct conflicting factor_blocks.
    with pytest.raises(ValueError, match='factor_dependency_binding_conflict'):
        render_single_file_strategy({
            'version': '1.0', 'factor_base_code': lift_minimal_factor_base(),
            'factor_blocks': ['from math import floor as op\n', 'from math import ceil as op\n'],
            'dependencies': {}, 'default_factor': 'FA', 'freq': 'daily', 'window': 5,
        })

    # Same-origin alias across factors still compiles and executes identically.
    fb.write_text(
        'from math import floor as op\nfrom utils.factor_base import FactorBase\n'
        'class FB(FactorBase):\n' + contract + '    def calculate_factor(self, data): return op(1.25)\n',
        encoding='utf-8',
    )
    out_ok = tmp_path / 'same_origin_bundle.py'
    assert builder.build_jq_strategy_main([
        '--public', '--factor-files', str(fa), str(fb), '--single-file', '--out', str(out_ok),
    ]) == 0
    for name in ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter'):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    ns = {'__name__': 'same_origin_bundle'}
    exec(out_ok.read_text(encoding='utf-8'), ns)
    assert (ns['FA'].calculate_factor(None, None), ns['FB'].calculate_factor(None, None)) == (1, 1)


@pytest.mark.parametrize(
    ('case_id', 'src', 'call_args', 'expected', 'expect_error'),
    [
        (
            'local_rebind_before_import',
            'class F:\n    def run(self, x):\n        d = x\n        from factors._shared import dep as d\n        return d.calc(x)\n',
            (7,),
            12,
            None,
        ),
        (
            'import_then_local_rebind',
            'class F:\n    def run(self, x):\n        from factors._shared import dep as d\n        a = d.calc(x)\n        d = x\n        return a + d\n',
            (7,),
            19,
            None,
        ),
        (
            'param_then_local_import',
            'class F:\n    def run(self, d):\n        before = d + 1\n        from factors._shared import dep as d\n        return before + d.calc(1)\n',
            (4,),
            11,
            None,
        ),
        (
            'conditional_import_ambiguous_fail_closed',
            'class F:\n    def run(self, x, flag):\n        d = x\n        if flag:\n            from factors._shared import dep as d\n        return d.calc(x)\n',
            (7, True),
            None,
            'factor_dependency_module_ref_unsupported',
        ),
        (
            'import_then_conditional_rebind_fail_closed',
            'class F:\n    def run(self, x, flag):\n        from factors._shared import dep as d\n        if flag:\n            d = x\n        return d.calc(x)\n',
            (7, False),
            None,
            'factor_dependency_module_ref_unsupported',
        ),
        (
            'r1_p1_1_early_return_rebind_entering_finally',
            'class F:\n    def run(self, x, flag):\n        from factors._shared import dep as d\n        class Local:\n            @staticmethod\n            def calc(v): return v * 2\n        try:\n            if flag:\n                d = Local\n                return 0\n        finally:\n            return d.calc(x)\n',
            (7, True),
            None,
            'factor_dependency_module_ref_unsupported',
        ),
        (
            'r1_p1_1_early_return_import_entering_finally',
            'class F:\n    def run(self, x, flag):\n        class Local:\n            @staticmethod\n            def calc(v): return v * 2\n        d = Local\n        try:\n            if flag:\n                from factors._shared import dep as d\n                return 0\n        finally:\n            return d.calc(x)\n',
            (7, True),
            None,
            'factor_dependency_module_ref_unsupported',
        ),
        (
            'r1_p1_1_try_untouched_alias_in_finally_ok',
            'class F:\n    def run(self, x):\n        from factors._shared import dep as d\n        try:\n            y = x + 1\n        finally:\n            return d.calc(y)\n',
            (7,),
            13,
            None,
        ),
        (
            'r2_p1_1_preserves_alias_after_try_finally',
            'class F:\n    def run(self, x, flag):\n        from factors._shared import dep as d\n        class Local:\n            @staticmethod\n            def calc(v): return v * 2\n        try:\n            if flag:\n                d = Local\n                return 0\n        finally:\n            pass\n        return d.calc(x)\n',
            (7, False),
            12,
            None,
        ),
        (
            'r2_p1_1_preserves_alias_after_try_finally_early_ret',
            'class F:\n    def run(self, x, flag):\n        from factors._shared import dep as d\n        class Local:\n            @staticmethod\n            def calc(v): return v * 2\n        try:\n            if flag:\n                d = Local\n                return 0\n        finally:\n            pass\n        return d.calc(x)\n',
            (7, True),
            0,
            None,
        ),
        (
            'r2_p1_1_finally_rebind_applies_after_try',
            'class F:\n    def run(self, x, flag):\n        from factors._shared import dep as d\n        class Local:\n            @staticmethod\n            def calc(v): return v * 2\n        try:\n            if flag:\n                return 0\n        finally:\n            d = Local\n        return d.calc(x)\n',
            (7, False),
            14,
            None,
        ),
        (
            'r2_p1_1_finally_conditional_rebind_fail_closed_after_try',
            'class F:\n    def run(self, x, flag):\n        from factors._shared import dep as d\n        class Local:\n            @staticmethod\n            def calc(v): return v * 2\n        try:\n            pass\n        finally:\n            if flag:\n                d = Local\n        return d.calc(x)\n',
            (7, False),
            None,
            'factor_dependency_module_ref_unsupported',
        ),
    ],
)
def test_inliner_function_local_rebind_with_factor_module_import(
    tmp_path, case_id, src, call_args, expected, expect_error
):
    """NERE-3977 CB3 (I5): function-local rebinding tracks stripped factor-module aliases in statement order and fails closed on branch ambiguity."""
    (tmp_path / 'factors' / '_shared').mkdir(parents=True)
    (tmp_path / 'factors' / '_shared' / 'dep.py').write_text('def calc(v):\n    return v + 5\n', encoding='utf-8')
    if expect_error is not None:
        with pytest.raises(ValueError, match=expect_error):
            inline_factors_imports(src, tmp_path, included_paths=set())
        return
    inlined = inline_factors_imports(src, tmp_path, included_paths=set())
    ns: dict = {}
    exec(compile(inlined, '<t>', 'exec'), ns, ns)
    assert ns['F']().run(*call_args) == expected, case_id



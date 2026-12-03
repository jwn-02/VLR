"""Notebook structure and command assembly only: no network or GPU execution."""
import ast
import json
from pathlib import Path

import pytest
from experiments.attention_vqa.evaluate import parse_args

NOTEBOOK = Path(__file__).resolve().parents[2] / 'notebooks/colab_attention_vqa.ipynb'


def cells():
    return json.loads(NOTEBOOK.read_text())['cells']


def test_notebook_cells_are_unexecuted_python():
    notebook = json.loads(NOTEBOOK.read_text())
    assert notebook['nbformat'] == 4
    for cell in cells():
        if cell['cell_type'] == 'code':
            assert cell['outputs'] == [] and cell['execution_count'] is None
            ast.parse(''.join(cell['source']))
    source = NOTEBOOK.read_text()
    assert '--no-checkout' not in source
    assert 'GITHUB_TOKEN' in source and 'GIT_ASKPASS' in source


@pytest.mark.parametrize('benchmark,count,expected', [('ocrbench', 5, 5), ('mmvp', 5, 6), ('mmvp', 100, 100)])
def test_notebook_evaluation_arguments_match_cli(tmp_path, benchmark, count, expected):
    config = next(''.join(c['source']) for c in cells() if c['cell_type'] == 'code' and 'REPO_URL =' in ''.join(c['source']))
    scope = {}
    exec(config, scope)
    calls = []
    scope.update(DRIVE_ROOT=tmp_path, commit='mock-commit',
                 datasets={benchmark: {'annotations': '/mock/annotations', 'image_root': '/mock/images'}},
                 cli=lambda module, arguments: calls.append((module, arguments)))
    function_cell = next(''.join(c['source']) for c in cells() if c['cell_type'] == 'code' and 'def evaluation_spec' in ''.join(c['source']))
    exec(function_cell, scope)
    spec = scope['evaluation_spec']('test', benchmark, count)
    args = parse_args(list(map(str, spec['arguments'])))
    assert args.num_samples == expected
    assert args.dtype == 'fp16' and args.quantization == '4bit'
    assert len(args.presets) == 12
    assert args.attention_compute_dtype == 'fp32'
    assert args.local_files_only and args.manifest == str(spec['manifest'])
    assert calls[0][0] == 'prepare_benchmark'
    assert not args.resume
    spec['output'].mkdir(parents=True)
    (spec['output'] / 'manifest.json').write_text('{}')
    scope['RETRY_FAILED'] = True
    resumed = scope['evaluation_spec']('test', benchmark, count)
    args = parse_args(list(map(str, resumed['arguments'])))
    assert args.resume and args.retry_failed
    assert resumed['output'] == spec['output']
    scope['LVR_STEPS'] += 1
    changed = scope['evaluation_spec']('test', benchmark, count)
    assert changed['output'] != spec['output']


def test_notebook_smoke_arguments_match_cli(tmp_path):
    from experiments.attention_vqa.run import parse_args as parse_run
    scope = {}
    config = next(''.join(c['source']) for c in cells() if c['cell_type'] == 'code' and 'REPO_URL =' in ''.join(c['source']))
    exec(config, scope)
    calls = []
    def fake_cli(module, arguments):
        assert module == 'run'
        args = parse_run(list(map(str, arguments)))
        assert args.dtype == 'fp16' and args.quantization == '4bit' and args.local_files_only
        assert args.attention_compute_dtype == 'fp32'
        calls.append(args)
        for preset in args.presets:
            directory = Path(args.output_dir) / preset
            directory.mkdir(parents=True)
            (directory / 'result.json').write_text('{}')
    scope.update(DRIVE_ROOT=tmp_path, commit='mock', SMOKE_IMAGE='/mock/image.jpg',
                 SMOKE_QUESTION='test?', cli=fake_cli)
    source = next(''.join(c['source']) for c in cells() if c['cell_type'] == 'code' and ''.join(c['source']).startswith('if RUN_SMOKE:'))
    exec(source, scope)
    exec(source, scope)
    assert len(calls) == 1  # Successful smoke reused without inference.
    first = Path(calls[0].output_dir)
    (first / 'baseline/result.json').unlink()  # interrupted/incomplete result
    (first.parent / 'attempt-0003/baseline').mkdir(parents=True)
    exec(source, scope)
    assert len(calls) == 2
    assert Path(calls[-1].output_dir).name == 'attempt-0004'
    assert (first.parent / 'attempt-0003/baseline').is_dir()


def test_git_failure_reports_stderr_without_token(monkeypatch, capsys):
    import subprocess
    scope = {}
    config = next(''.join(c['source']) for c in cells() if c['cell_type'] == 'code' and 'REPO_URL =' in ''.join(c['source']))
    exec(config, scope)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(
        a[0], 128, '', 'fatal: authentication failed token-secret'))
    with pytest.raises(RuntimeError, match='authentication failed') as error:
        scope['run'](['git', 'clone', 'https://github.com/example/repo.git'],
                     env={'LVR_GITHUB_TOKEN': 'token-secret'})
    assert 'token-secret' not in str(error.value)
    output = capsys.readouterr().out
    assert 'token-secret' not in output and '[REDACTED]' in output


def test_smoke_manifest_changes_with_adapter_without_overwriting(tmp_path):
    scope = {}
    config = next(''.join(c['source']) for c in cells() if c['cell_type'] == 'code' and 'REPO_URL =' in ''.join(c['source']))
    exec(config, scope)
    project = tmp_path / 'project'
    modules = project / 'experiments/attention_vqa'
    (modules / 'benchmarks').mkdir(parents=True)
    adapter = modules / 'benchmarks/ocrbench.py'
    adapter.write_text('# old adapter')
    (modules / 'benchmark_manifest.py').write_text('# manifest')
    annotations = tmp_path / 'annotations.json'
    annotations.write_text('[]')
    paths = []
    def fake_cli(module, arguments):
        if module == 'prepare_benchmark':
            path = Path(arguments[arguments.index('--output') + 1])
            paths.append(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'samples': [{'image': '/mock/image', 'question': 'q'}]}))
        else:
            directory = Path(arguments[arguments.index('--output_dir') + 1]) / 'baseline'
            directory.mkdir(parents=True)
            (directory / 'result.json').write_text('{}')
    scope.update(PROJECT=project, DRIVE_ROOT=tmp_path, commit='fixed', cli=fake_cli,
                 BENCHMARKS=['ocrbench'], datasets={'ocrbench': {'annotations': str(annotations), 'image_root': str(tmp_path)}})
    source = next(''.join(c['source']) for c in cells() if c['cell_type'] == 'code' and ''.join(c['source']).startswith('if RUN_SMOKE:'))
    exec(source, scope)
    exec(source, scope)
    assert paths[0] == paths[1]
    adapter.write_text('# corrected adapter')
    exec(source, scope)
    assert paths[2] != paths[0]
    assert paths[0].is_file() and paths[2].is_file()

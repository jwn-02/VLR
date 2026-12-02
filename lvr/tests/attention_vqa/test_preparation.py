import json
from pathlib import Path
from unittest.mock import Mock
import zipfile

import pytest
from PIL import Image

from experiments.attention_vqa.benchmark_manifest import make_manifest
from experiments.attention_vqa.prepare_benchmark import validate, extract_images, main
from experiments.attention_vqa.server_run import main as launch, PRESETS
from test_benchmarks import mmvp_fixture


def ocr(tmp_path, n=100):
    Image.new('RGB', (4, 4)).save(tmp_path / 'image.png')
    rows = [{'id': str(i), 'image_path': 'image.png', 'question': 'test', 'answers': ['yes'],
             'dataset_name': 'mock', 'type': 'A' if i < n * .7 else 'B'} for i in range(n)]
    path = tmp_path / 'OCRBench.json'
    path.write_text(json.dumps(rows))
    return path


def test_stratified_proportional_repeatable(tmp_path):
    path = ocr(tmp_path)
    samples = validate('ocrbench', path, tmp_path)
    a = make_manifest(samples, 'ocrbench', path, tmp_path, 42, 10, 'stratified')
    assert a == make_manifest(samples, 'ocrbench', path, tmp_path, 42, 10, 'stratified')
    assert sum(s['category'] == 'A' for s in a['samples']) == 7
    assert len({s['sample_id'] for s in a['samples']}) == 10
    assert a != make_manifest(samples, 'ocrbench', path, tmp_path, 43, 10, 'stratified')
    assert a == make_manifest(list(reversed(samples)), 'ocrbench', path, tmp_path, 42, 10, 'stratified')


def test_image_validation_missing_corrupt_and_escape(tmp_path):
    path = ocr(tmp_path)
    (tmp_path / 'image.png').unlink()
    with pytest.raises(ValueError, match='Missing image'):
        validate('ocrbench', path, tmp_path)
    (tmp_path / 'image.png').write_text('invalid')
    with pytest.raises(ValueError, match='Invalid image'):
        validate('ocrbench', path, tmp_path)
    rows = json.loads(path.read_text())
    rows[0]['image_path'] = '../outside.jpg'
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='escapes'):
        validate('ocrbench', path, tmp_path)


def test_safe_archive(tmp_path):
    archive = tmp_path / 'mock.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('folder/test.txt', 'ok')
    extract_images(archive, tmp_path / 'out')
    assert (tmp_path / 'out/folder/test.txt').read_text() == 'ok'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('../escape', 'bad')
    with pytest.raises(ValueError, match='escapes'):
        extract_images(archive, tmp_path / 'bad')


def test_pair_manifest(tmp_path):
    path = mmvp_fixture(tmp_path)
    for i in range(1, 5):
        Image.new('RGB', (4, 4)).save(tmp_path / f'{i}.jpg')
    samples = validate('mmvp', path, tmp_path)
    manifest = make_manifest(samples, 'mmvp', path, tmp_path, 42, 2)
    assert manifest['samples'][0]['pair_id'] == manifest['samples'][1]['pair_id']
    with pytest.raises(ValueError):
        make_manifest(samples, 'mmvp', path, tmp_path, 42, 3)


@pytest.mark.parametrize('stage,count', [('smoke', 10), ('pilot', 100)])
def test_launcher_offline_all_presets_and_manifest(tmp_path, monkeypatch, stage, count):
    path = ocr(tmp_path)
    descriptor = tmp_path / 'dataset.json'
    descriptor.write_text(json.dumps({'benchmark': 'ocrbench', 'annotations': str(path), 'image_root': str(tmp_path)}))
    forbidden = Mock(side_effect=AssertionError('GPU/download must not run'))
    monkeypatch.setattr('experiments.attention_vqa.server_run.subprocess.run', forbidden)
    argv = ['--stage', stage, '--dataset', str(descriptor), '--output_dir', str(tmp_path / 'output'), '--dry_run']
    command = launch(argv)
    assert command == launch(argv)
    assert command[command.index('--dtype')+1] == 'fp16'
    assert command[command.index('--quantization')+1] == '4bit'
    assert command[command.index('--presets')+1:] == list(PRESETS)
    from experiments.attention_vqa.run import PRESETS as existing
    assert set(PRESETS) == set(existing) and len(PRESETS) == 12
    manifest = json.loads((tmp_path / 'output/prepared_manifest.json').read_text())
    assert len(manifest['samples']) == count
    forbidden.assert_not_called()


def test_prepared_manifest_mismatch_before_loading(tmp_path):
    from experiments.attention_vqa.evaluate import evaluate, parse_args
    path = ocr(tmp_path)
    output = tmp_path / 'manifest.json'
    main(['manifest', '--benchmark', 'ocrbench', '--annotations', str(path), '--image_root', str(tmp_path),
          '--num_samples', '10', '--seed', '42', '--sampling', 'stratified', '--output', str(output)])
    args = parse_args(['--benchmark', 'ocrbench', '--annotations', str(path), '--image_root', str(tmp_path),
                      '--manifest', str(output), '--output_dir', str(tmp_path / 'run'), '--num_samples', '10',
                      '--sampling', 'stratified', '--seed', '43'])
    loader = Mock(side_effect=AssertionError('must validate before loading'))
    with pytest.raises(ValueError, match='manifest mismatch'):
        evaluate(args, loader=loader)
    loader.assert_not_called()


def test_mmvp_download_mocked_and_validated(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from experiments.attention_vqa.prepare_benchmark import download
    def snapshot(repo, **kwargs):
        root = Path(kwargs['local_dir'])
        mmvp_fixture(root).rename(root / 'Questions.csv')
        images = root / 'MMVP Images'
        images.mkdir()
        for i in range(1, 5):
            Image.new('RGB', (4, 4)).save(images / f'{i}.jpg')
        assert kwargs['revision'] == 'pinned'
    monkeypatch.setattr('huggingface_hub.HfApi', lambda: SimpleNamespace(dataset_info=lambda *a, **k: SimpleNamespace(sha='pinned')))
    monkeypatch.setattr('huggingface_hub.snapshot_download', snapshot)
    result = download('mmvp', tmp_path / 'download')
    assert result['samples'] == 4
    assert result['source']['revision'] == 'pinned'


def test_ocr_download_mocked_archive_layout(tmp_path, monkeypatch):
    import io
    import sys
    from types import SimpleNamespace
    from experiments.attention_vqa.prepare_benchmark import download
    def retrieve(url, destination):
        assert '/pinned/OCRBench/OCRBench/OCRBench.json' in url
        Path(destination).write_text(json.dumps([{'image_path': 'nested/image.png', 'question': 'q',
            'answers': ['yes'], 'dataset_name': 'mock', 'type': 'text'}]))
    def archive(**kwargs):
        blob = io.BytesIO()
        Image.new('RGB', (4, 4)).save(blob, format='PNG')
        with zipfile.ZipFile(kwargs['output'], 'w') as stream:
            stream.writestr('OCRBench_Images/nested/image.png', blob.getvalue())
        return kwargs['output']
    monkeypatch.setattr('urllib.request.urlopen', lambda *a: io.BytesIO(b'{"sha":"pinned"}'))
    monkeypatch.setattr('urllib.request.urlretrieve', retrieve)
    monkeypatch.setitem(sys.modules, 'gdown', SimpleNamespace(download=archive))
    result = download('ocrbench', tmp_path / 'download')
    assert result['samples'] == 1
    assert result['image_root'].endswith('extracted/OCRBench_Images')
    assert len(result['source']['archive_sha256']) == 64

"""Explicit dataset downloads, offline image validation, and frozen manifests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request
import zipfile

from .benchmarks import load_samples
from .benchmark_manifest import make_manifest
from .benchmark_summary import atomic_json

OCR_REPO = 'Yuliang-Liu/MultimodalOCR'
OCR_IMAGES = '1a3VRJx3V3SdOmPr7499Ky0Ug8AwqGUHO'


def extract_images(archive, destination):
    """Extract regular files only; reject traversal and archive links."""
    destination = Path(destination).resolve()
    def target(name):
        path = (destination / name).resolve()
        if not path.is_relative_to(destination):
            raise ValueError('Archive path escapes destination')
        return path
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                path = target(member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Archive symlinks are unsupported')
                if member.is_dir():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as src, path.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as source:
            for member in source:
                path = target(member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError('Archive contains nonregular file')
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as src, path.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
    else:
        raise ValueError('Expected ZIP or TAR image archive; check download/quota response')


def validate(benchmark, annotations, image_root):
    from PIL import Image
    root = Path(image_root).resolve()
    samples = load_samples(benchmark, annotations, root)
    for sample in samples:
        image = Path(sample['image'])
        if not image.is_relative_to(root):
            raise ValueError(f'Image escapes image_root: {image}')
        if not image.is_file():
            raise ValueError(f'Missing image: {image}')
        try:
            with Image.open(image) as opened:
                opened.verify()
        except Exception as exc:
            raise ValueError(f'Invalid image: {image}') from exc
    return samples


def download(benchmark, destination, revision='main'):
    """Only called by the explicit download subcommand; never by evaluation."""
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=False)
    if benchmark == 'mmvp':
        from huggingface_hub import HfApi, snapshot_download
        commit = HfApi().dataset_info('MMVP/MMVP', revision=revision).sha
        snapshot_download('MMVP/MMVP', repo_type='dataset', revision=commit,
                          local_dir=str(root), allow_patterns=['Questions.csv', 'MMVP Images/*'])
        annotations, images = root / 'Questions.csv', root / 'MMVP Images'
        provenance = {'repo': 'MMVP/MMVP', 'revision': commit}
    else:
        import gdown
        with urllib.request.urlopen(f'https://api.github.com/repos/{OCR_REPO}/commits/{revision}') as response:
            commit = json.load(response)['sha']
        url = f'https://raw.githubusercontent.com/{OCR_REPO}/{commit}/OCRBench/OCRBench/OCRBench.json'
        annotations = root / 'OCRBench.json'
        urllib.request.urlretrieve(url, annotations)
        archive = root / 'images.archive'
        if not gdown.download(id=OCR_IMAGES, output=str(archive), quiet=False):
            raise RuntimeError('OCRBench image download failed')
        extract_images(archive, root / 'extracted')
        rows = json.loads(annotations.read_text())
        relative = [Path(row['image_path']) for row in rows]
        candidates = [root / 'extracted', *(p for p in (root / 'extracted').rglob('*') if p.is_dir())]
        matches = [p for p in candidates if all((p / name).is_file() for name in relative)]
        if len(matches) != 1:
            raise ValueError('Cannot uniquely resolve OCRBench image_root; inspect extracted archive')
        images = matches[0]
        digest = hashlib.sha256()
        with archive.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        provenance = {'repo': OCR_REPO, 'revision': commit, 'images_drive_id': OCR_IMAGES,
                      'archive_sha256': digest.hexdigest()}
    samples = validate(benchmark, annotations, images)
    report = {'benchmark': benchmark, 'annotations': str(annotations), 'image_root': str(images),
              'samples': len(samples), 'categories': dict(Counter(s['category'] for s in samples)),
              'source': provenance}
    atomic_json(root / 'dataset.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    down = sub.add_parser('download', help='Explicit network download, no model loading')
    down.add_argument('--benchmark', required=True, choices=['ocrbench', 'mmvp'])
    down.add_argument('--destination', required=True)
    down.add_argument('--revision', default='main')
    for command in ('validate', 'manifest'):
        p = sub.add_parser(command)
        p.add_argument('--benchmark', required=True, choices=['ocrbench', 'mmvp'])
        p.add_argument('--annotations', required=True)
        p.add_argument('--image_root', required=True)
        if command == 'manifest':
            p.add_argument('--seed', type=int, default=42)
            p.add_argument('--num_samples', type=int)
            p.add_argument('--sampling', choices=['random', 'stratified'], default='random')
            p.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.command == 'download':
        result = download(args.benchmark, args.destination, args.revision)
    else:
        samples = validate(args.benchmark, args.annotations, args.image_root)
        result = {'samples': len(samples), 'categories': dict(Counter(s['category'] for s in samples))}
        if args.command == 'manifest':
            if not 0 <= args.seed < 2**32:
                parser.error('seed must be uint32')
            result = make_manifest(samples, args.benchmark, args.annotations, args.image_root,
                                   args.seed, args.num_samples, args.sampling)
            path = Path(args.output)
            if path.exists():
                if json.loads(path.read_text()) != result:
                    raise ValueError('Existing manifest differs; use a new path')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

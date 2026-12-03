"""T4 preparation profile: validate, freeze manifest, then invoke existing evaluator."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from .prepare_benchmark import main as prepare

PRESETS = ('baseline', 'lv_boost', 'tl_boost', 'dual_boost', 'lv_suppression',
           'tl_suppression', 'lv_masking', 'tl_masking', 'path_tl_boost',
           'path_dual_boost', 'random_path_tl_boost', 'random_path_dual_boost')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['smoke', 'pilot'], required=True)
    parser.add_argument('--dataset', required=True, help='dataset.json from downloader or manually created descriptor')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--model', default='vincentleebang/LVR-7B')
    parser.add_argument('--revision')
    parser.add_argument('--attention_compute_dtype', choices=['native', 'fp32'], default='fp32')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--presets', nargs='+', choices=PRESETS, default=list(PRESETS))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--retry_failed', action='store_true')
    parser.add_argument('--local_files_only', action='store_true')
    parser.add_argument('--dry_run', action='store_true', help='Validate data and prepare manifest, but do not load/download model or execute GPU')
    args = parser.parse_args(argv)
    if args.retry_failed and not args.resume:
        parser.error('--retry_failed requires --resume')
    descriptor = json.loads(Path(args.dataset).read_text())
    benchmark = descriptor['benchmark']
    count = 100 if args.stage == 'pilot' else (10 if benchmark == 'ocrbench' else 2)
    output = Path(args.output_dir).resolve()
    manifest = output / 'prepared_manifest.json'
    common = ['--benchmark', benchmark, '--annotations', descriptor['annotations'],
              '--image_root', descriptor['image_root'], '--seed', str(args.seed),
              '--num_samples', str(count), '--sampling', 'stratified' if benchmark == 'ocrbench' else 'random']
    prepare(['manifest', *common, '--output', str(manifest)])
    command = [sys.executable, '-m', 'experiments.attention_vqa.evaluate', *common,
               '--manifest', str(manifest), '--output_dir', str(output), '--model', args.model,
               '--device', 'cuda:0', '--dtype', 'fp16', '--quantization', '4bit',
               '--attention_compute_dtype', args.attention_compute_dtype,
               '--lvr_steps', '2' if args.stage == 'smoke' else '8',
               '--max_new_tokens', '128' if args.stage == 'smoke' else '512',
               '--presets', *args.presets]
    for flag in ('resume', 'retry_failed', 'local_files_only'):
        if getattr(args, flag):
            command.append('--' + flag)
    if args.revision:
        command.extend(['--revision', args.revision])
    print(shlex.join(command))
    if not args.dry_run:
        subprocess.run(command, check=True)
    return command


if __name__ == '__main__':
    main()

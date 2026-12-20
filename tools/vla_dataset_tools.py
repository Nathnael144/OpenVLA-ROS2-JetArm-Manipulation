#!/usr/bin/env python3
import argparse
import csv
import shutil
import json
from pathlib import Path
from collections import Counter
import random


def load_episode(episode_json: Path):
    errors = []
    data = None
    try:
        data = json.loads(episode_json.read_text(encoding='utf-8'))
    except Exception as exc:
        return {
            'episode': episode_json.parent.name,
            'episode_json': str(episode_json),
            'valid': False,
            'errors': [f'json_parse_error: {exc}'],
        }

    steps = data.get('steps', [])
    frames_dir = episode_json.parent / 'frames'
    depth_dir = episode_json.parent / 'depth'
    frame_count = len(list(frames_dir.glob('*.jpg'))) if frames_dir.exists() else 0
    depth_count = len(list(depth_dir.glob('*.png'))) if depth_dir.exists() else 0

    if not isinstance(steps, list):
        errors.append('steps_not_list')
        steps = []

    if data.get('num_steps') != len(steps):
        errors.append(f'num_steps_mismatch:{data.get("num_steps")}!={len(steps)}')

    if frame_count != len(steps):
        errors.append(f'frame_count_mismatch:{frame_count}!={len(steps)}')

    if steps:
        first = steps[0]
        last = steps[-1]
    else:
        first = {}
        last = {}

    has_camera_info = bool(first.get('camera_info')) if steps else False
    if steps and not has_camera_info:
        errors.append('missing_camera_info')

    for idx, step in enumerate(steps):
        if step.get('step_index') != idx:
            errors.append(f'step_index_mismatch_at:{idx}')
            break
        if 'joint_state' not in step:
            errors.append(f'missing_joint_state_at:{idx}')
            break
        if 'action' not in step:
            errors.append(f'missing_action_at:{idx}')
            break

    return {
        'episode': episode_json.parent.name,
        'episode_json': str(episode_json),
        'valid': len(errors) == 0,
        'errors': errors,
        'success': bool(data.get('success', False)),
        'num_steps': len(steps),
        'frame_count': frame_count,
        'depth_count': depth_count,
        'instruction': data.get('instruction', ''),
        'has_camera_info': has_camera_info,
        'first_action': first.get('action', {}).get('action_type', ''),
        'last_action': last.get('action', {}).get('action_type', ''),
        'record_depth': bool(data.get('record_depth', False)),
        'started_at': data.get('started_at', ''),
        'ended_at': data.get('ended_at', ''),
    }


def collect_reports(dataset_dir: Path):
    return [load_episode(path) for path in sorted(dataset_dir.glob('episode_*/episode.json'))]


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv_rows(path: Path):
    with open(path, 'r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {'1', 'true', 'yes'}


def normalize_instruction(text: str) -> str:
    return ' '.join((text or '').strip().split())


def instruction_is_training_ready(text: str) -> bool:
    text = normalize_instruction(text)
    if not text:
        return False
    lowered = text.lower()
    if lowered.startswith(':'):
        return False
    if lowered in {':success', ':fail', ':start', ':quit', 'success', 'fail'}:
        return False
    if 'ros2 run' in lowered or 'vla_keyboard_teleop_node' in lowered:
        return False
    if len(text) < 8:
        return False
    return True


def cmd_validate(args):
    dataset_dir = Path(args.dataset_dir)
    reports = collect_reports(dataset_dir)
    fieldnames = [
        'episode', 'episode_json', 'valid', 'success', 'num_steps', 'frame_count',
        'depth_count', 'instruction', 'has_camera_info', 'first_action',
        'last_action', 'record_depth', 'started_at', 'ended_at', 'errors',
    ]
    rows = []
    for report in reports:
        row = dict(report)
        row['errors'] = ';'.join(report.get('errors', []))
        rows.append(row)

    if args.out:
        write_csv(Path(args.out), rows, fieldnames)

    valid_count = sum(1 for report in reports if report.get('valid'))
    success_count = sum(1 for report in reports if report.get('valid') and report.get('success'))
    failed_count = sum(1 for report in reports if report.get('valid') and not report.get('success'))
    print(json.dumps({
        'dataset_dir': str(dataset_dir),
        'episodes': len(reports),
        'valid_episodes': valid_count,
        'successful_episodes': success_count,
        'failed_episodes': failed_count,
        'invalid_episodes': len(reports) - valid_count,
        'csv': str(args.out) if args.out else None,
    }, indent=2))


def cmd_manifests(args):
    dataset_dir = Path(args.dataset_dir)
    reports = [report for report in collect_reports(dataset_dir) if report.get('valid')]
    manifest_dir = Path(args.out_dir)
    base_fields = [
        'episode', 'episode_json', 'success', 'num_steps', 'frame_count',
        'depth_count', 'instruction', 'has_camera_info', 'first_action',
        'last_action', 'record_depth', 'started_at', 'ended_at',
    ]
    all_rows = [{key: report.get(key, '') for key in base_fields} for report in reports]
    success_rows = [row for row in all_rows if row['success']]
    failed_rows = [row for row in all_rows if not row['success']]

    write_csv(manifest_dir / 'all_episodes.csv', all_rows, base_fields)
    write_csv(manifest_dir / 'successful_episodes.csv', success_rows, base_fields)
    write_csv(manifest_dir / 'failed_episodes.csv', failed_rows, base_fields)

    print(json.dumps({
        'manifest_dir': str(manifest_dir),
        'all_episodes': len(all_rows),
        'successful_episodes': len(success_rows),
        'failed_episodes': len(failed_rows),
    }, indent=2))


def cmd_training_ready(args):
    dataset_dir = Path(args.dataset_dir)
    reports = [report for report in collect_reports(dataset_dir) if report.get('valid')]
    rows = []
    for report in reports:
        instruction = normalize_instruction(report.get('instruction', ''))
        if not report.get('success'):
            continue
        if int(report.get('num_steps', 0) or 0) <= 0:
            continue
        if not report.get('has_camera_info'):
            continue
        if not instruction_is_training_ready(instruction):
            continue

        row = {
            'episode': report.get('episode', ''),
            'episode_json': report.get('episode_json', ''),
            'num_steps': report.get('num_steps', 0),
            'frame_count': report.get('frame_count', 0),
            'depth_count': report.get('depth_count', 0),
            'instruction': instruction,
            'has_camera_info': report.get('has_camera_info', False),
            'first_action': report.get('first_action', ''),
            'last_action': report.get('last_action', ''),
            'record_depth': report.get('record_depth', False),
            'started_at': report.get('started_at', ''),
            'ended_at': report.get('ended_at', ''),
        }
        rows.append(row)

    fieldnames = list(rows[0].keys()) if rows else [
        'episode', 'episode_json', 'num_steps', 'frame_count', 'depth_count',
        'instruction', 'has_camera_info', 'first_action', 'last_action',
        'record_depth', 'started_at', 'ended_at',
    ]
    out_path = Path(args.out)
    write_csv(out_path, rows, fieldnames)

    balanced_rows = rows
    if args.max_per_instruction is not None:
        counts = Counter()
        balanced_rows = []
        for row in sorted(rows, key=lambda r: (r['instruction'], r['episode'])):
            key = row['instruction']
            if counts[key] >= args.max_per_instruction:
                continue
            counts[key] += 1
            balanced_rows.append(row)
    balanced_out = Path(args.balanced_out)
    write_csv(balanced_out, balanced_rows, fieldnames)

    print(json.dumps({
        'training_ready_rows': len(rows),
        'balanced_rows': len(balanced_rows),
        'out': str(out_path),
        'balanced_out': str(balanced_out),
        'max_per_instruction': args.max_per_instruction,
    }, indent=2))


def stratified_split(rows, train_ratio, val_ratio, test_ratio, seed):
    grouped = {}
    for row in rows:
        grouped.setdefault(row['instruction'], []).append(row)

    train_rows, val_rows, test_rows = [], [], []
    rng = random.Random(seed)

    for instruction, group in sorted(grouped.items()):
        group = sorted(group, key=lambda r: r['episode'])
        rng.shuffle(group)
        n = len(group)
        test_n = int(round(n * test_ratio))
        val_n = int(round(n * val_ratio))
        if n >= 5 and test_n == 0:
            test_n = 1
        if n >= 3 and val_n == 0:
            val_n = 1
        if test_n + val_n >= n:
            overflow = test_n + val_n - (n - 1)
            while overflow > 0 and test_n > 0:
                test_n -= 1
                overflow -= 1
            while overflow > 0 and val_n > 0:
                val_n -= 1
                overflow -= 1
        train_n = n - val_n - test_n
        if train_n <= 0:
            train_n = max(1, n - 1)
            if val_n > test_n and val_n > 0:
                val_n -= 1
            elif test_n > 0:
                test_n -= 1

        train_rows.extend(group[:train_n])
        val_rows.extend(group[train_n:train_n + val_n])
        test_rows.extend(group[train_n + val_n:train_n + val_n + test_n])

    return train_rows, val_rows, test_rows


def cmd_split_manifest(args):
    manifest_path = Path(args.manifest)
    rows = read_csv_rows(manifest_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows, test_rows = stratified_split(
        rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    fieldnames = list(rows[0].keys()) if rows else []
    write_csv(out_dir / 'train.csv', train_rows, fieldnames)
    write_csv(out_dir / 'val.csv', val_rows, fieldnames)
    write_csv(out_dir / 'test.csv', test_rows, fieldnames)
    print(json.dumps({
        'manifest': str(manifest_path),
        'out_dir': str(out_dir),
        'train_rows': len(train_rows),
        'val_rows': len(val_rows),
        'test_rows': len(test_rows),
        'seed': args.seed,
    }, indent=2))


def flatten_episode_to_steps(episode_row):
    episode_json = Path(episode_row['episode_json'])
    data = json.loads(episode_json.read_text(encoding='utf-8'))
    episode_dir = episode_json.parent
    steps = []
    for step in data.get('steps', []):
        action = step.get('action', {})
        joint_state = step.get('joint_state', {})
        camera_info = step.get('camera_info', {})
        steps.append({
            'episode': episode_row['episode'],
            'episode_json': str(episode_json),
            'instruction': normalize_instruction(episode_row['instruction']),
            'step_index': int(step.get('step_index', 0)),
            'image_path': str((episode_dir / step.get('image_path', '')).resolve()),
            'depth_path': str((episode_dir / step['depth_path']).resolve()) if step.get('depth_path') else '',
            'action_type': action.get('action_type', ''),
            'action_json': json.dumps(action, ensure_ascii=True, separators=(',', ':')),
            'joint_state_json': json.dumps(joint_state, ensure_ascii=True, separators=(',', ':')),
            'camera_info_json': json.dumps(camera_info, ensure_ascii=True, separators=(',', ':')),
            'record_depth': int(parse_bool(episode_row.get('record_depth', False))),
        })
    return steps


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + '\n')


def make_step_rows_portable(step_rows, out_dir: Path):
    images_root = out_dir / 'images'
    depth_root = out_dir / 'depth'
    portable_rows = []
    copied_images = set()
    copied_depth = set()

    for row in step_rows:
        portable = dict(row)

        src_image = Path(row['image_path'])
        if not src_image.exists():
            raise FileNotFoundError(f'missing image file: {src_image}')
        image_rel = Path(row['episode']) / src_image.name
        dst_image = images_root / image_rel
        dst_image.parent.mkdir(parents=True, exist_ok=True)
        if image_rel not in copied_images:
            shutil.copy2(src_image, dst_image)
            copied_images.add(image_rel)
        portable['image_path'] = str(Path('images') / image_rel)

        src_depth_text = row.get('depth_path', '')
        if src_depth_text:
            src_depth = Path(src_depth_text)
            if not src_depth.exists():
                raise FileNotFoundError(f'missing depth file: {src_depth}')
            depth_rel = Path(row['episode']) / src_depth.name
            dst_depth = depth_root / depth_rel
            dst_depth.parent.mkdir(parents=True, exist_ok=True)
            if depth_rel not in copied_depth:
                shutil.copy2(src_depth, dst_depth)
                copied_depth.add(depth_rel)
            portable['depth_path'] = str(Path('depth') / depth_rel)
        else:
            portable['depth_path'] = ''

        portable_rows.append(portable)

    return portable_rows, len(copied_images), len(copied_depth)


def cmd_export_vla(args):
    split_dir = Path(args.split_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    episode_fields = None
    step_fields = None
    portable_mode = bool(args.copy_media)
    total_copied_images = 0
    total_copied_depth = 0

    for split_name in ['train', 'val', 'test']:
        split_csv = split_dir / f'{split_name}.csv'
        rows = read_csv_rows(split_csv)
        episode_fields = list(rows[0].keys()) if rows and episode_fields is None else episode_fields
        write_csv(out_dir / f'{split_name}_episodes.csv', rows, episode_fields or [])

        step_rows = []
        for row in rows:
            step_rows.extend(flatten_episode_to_steps(row))
        if portable_mode:
            step_rows, copied_images, copied_depth = make_step_rows_portable(step_rows, out_dir)
            total_copied_images += copied_images
            total_copied_depth += copied_depth
        if step_rows and step_fields is None:
            step_fields = list(step_rows[0].keys())
        write_csv(out_dir / f'{split_name}_steps.csv', step_rows, step_fields or [])
        write_jsonl(out_dir / f'{split_name}_steps.jsonl', step_rows)
        summary[split_name] = {
            'episodes': len(rows),
            'steps': len(step_rows),
        }

    spec = {
        'format_version': 1,
        'description': 'JetArm VLA step-level export for the first baseline.',
        'splits': summary,
        'portable_media': portable_mode,
        'episode_csv_pattern': '{split}_episodes.csv',
        'step_csv_pattern': '{split}_steps.csv',
        'step_jsonl_pattern': '{split}_steps.jsonl',
        'step_record_fields': [
            'episode',
            'episode_json',
            'instruction',
            'step_index',
            'image_path',
            'depth_path',
            'action_type',
            'action_json',
            'joint_state_json',
            'camera_info_json',
            'record_depth',
        ],
    }
    with open(out_dir / 'dataset_spec.json', 'w', encoding='utf-8') as handle:
        json.dump(spec, handle, indent=2)
    print(json.dumps({
        'split_dir': str(split_dir),
        'out_dir': str(out_dir),
        'summary': summary,
        'portable_media': portable_mode,
        'copied_images': total_copied_images,
        'copied_depth_files': total_copied_depth,
    }, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Validate and index JetArm VLA episodes.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    validate = subparsers.add_parser('validate', help='Validate all episodes and optionally export a CSV report.')
    validate.add_argument('--dataset-dir', default='/tmp/jetarm_vla_dataset')
    validate.add_argument('--out', default='experiments/vla_finetune/episode_validation.csv')
    validate.set_defaults(func=cmd_validate)

    manifests = subparsers.add_parser('manifests', help='Write clean manifests for valid successful and failed demos.')
    manifests.add_argument('--dataset-dir', default='/tmp/jetarm_vla_dataset')
    manifests.add_argument('--out-dir', default='experiments/vla_finetune/manifests')
    manifests.set_defaults(func=cmd_manifests)

    training = subparsers.add_parser(
        'training-ready',
        help='Write a training-ready manifest with successful, non-zero-step, camera-info episodes.',
    )
    training.add_argument('--dataset-dir', default='/tmp/jetarm_vla_dataset')
    training.add_argument('--out', default='experiments/vla_finetune/manifests/training_ready_episodes.csv')
    training.add_argument(
        '--balanced-out',
        default='experiments/vla_finetune/manifests/training_ready_balanced_episodes.csv',
    )
    training.add_argument(
        '--max-per-instruction',
        type=int,
        default=4,
        help='Maximum episodes to keep per normalized instruction in the balanced manifest.',
    )
    training.set_defaults(func=cmd_training_ready)

    split = subparsers.add_parser(
        'split-manifest',
        help='Create deterministic train/val/test CSV splits from a manifest.',
    )
    split.add_argument('--manifest', required=True)
    split.add_argument('--out-dir', required=True)
    split.add_argument('--train-ratio', type=float, default=0.7)
    split.add_argument('--val-ratio', type=float, default=0.15)
    split.add_argument('--test-ratio', type=float, default=0.15)
    split.add_argument('--seed', type=int, default=42)
    split.set_defaults(func=cmd_split_manifest)

    export = subparsers.add_parser(
        'export-vla',
        help='Export split manifests into episode-level and step-level files for VLA training.',
    )
    export.add_argument('--split-dir', required=True)
    export.add_argument('--out-dir', required=True)
    export.add_argument(
        '--copy-media',
        action='store_true',
        help='Copy referenced RGB/depth files into the export and rewrite paths to be portable.',
    )
    export.set_defaults(func=cmd_export_vla)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()

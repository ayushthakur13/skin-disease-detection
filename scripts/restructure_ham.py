import os
import csv
import shutil
from pathlib import Path

"""
Reorganize data/processed/HAM10000 into class subfolders using data/raw/HAM10000/HAM10000_metadata.csv
Expected dx classes: akiec, bcc, bkl, df, nv, mel, vasc
"""

def main() -> int:
    root = Path(__file__).resolve().parents[1]
    proc = root / 'data' / 'processed' / 'HAM10000'
    meta = root / 'data' / 'raw' / 'HAM10000' / 'HAM10000_metadata.csv'

    print(f'Processed dir: {proc}')
    print(f'Metadata CSV:  {meta}')

    if not proc.exists():
        print('ERROR: Processed HAM10000 directory not found')
        return 1
    if not meta.exists():
        print('ERROR: HAM10000 metadata CSV not found')
        return 1

    # Load mapping image_id -> dx
    mapping = {}
    with open(meta, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if 'image_id' not in reader.fieldnames or 'dx' not in reader.fieldnames:
            print('ERROR: Metadata CSV missing required columns (image_id, dx). Found:', reader.fieldnames)
            return 1
        for row in reader:
            mapping[row['image_id']] = row['dx']

    classes = {'akiec','bcc','bkl','df','nv','mel','vasc'}
    for cls in classes:
        (proc / cls).mkdir(parents=True, exist_ok=True)

    moved = 0
    skipped = 0

    # Move files sitting directly under HAM10000 into their dx folder
    for name in os.listdir(proc):
        p = proc / name
        if not p.is_file():
            continue
        stem = p.stem
        # Allow for processed suffix like *_proc
        if stem.endswith('_proc'):
            stem = stem[:-5]
        dx = mapping.get(stem)
        if not dx:
            skipped += 1
            continue
        target_dir = proc / dx
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / p.name
        try:
            shutil.move(str(p), str(target))
            moved += 1
        except Exception as e:
            print('WARN: Failed to move', p, '->', target, e)
            skipped += 1

    print('Moved:', moved, 'Skipped:', skipped)
    print('Class counts:')
    for cls in sorted(classes):
        cnt = len(list((proc/cls).glob('*')))
        print(f'  {cls}: {cnt}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())

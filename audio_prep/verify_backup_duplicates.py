#!/usr/bin/env python3
import os
from pathlib import Path
import hashlib
import sys

_DEDUP = Path(os.environ.get('ZXF_DEDUP_DIR', '.'))
backup = _DEDUP / 'zhang_xuefeng_backup_duplicates_by_size.tsv'
nonbackup = _DEDUP / 'zhang_xuefeng_nonbackup_video_manifest.tsv'
backup_hashes = _DEDUP / 'zhang_xuefeng_backup_duplicate_hashes.tsv'
nonbackup_hashes = _DEDUP / 'zhang_xuefeng_nonbackup_same_size_hashes.tsv'
nonbackup_candidates = _DEDUP / 'zhang_xuefeng_nonbackup_same_size_candidates.tsv'
verified = _DEDUP / 'zhang_xuefeng_verified_backup_duplicates.tsv'

def read_manifest(path):
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            size, p = line.split('\t', 1)
            rows.append((int(size), p))
    return rows

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

backup_rows = read_manifest(backup)
backup_sizes = {size for size, _ in backup_rows}
nonbackup_rows = [row for row in read_manifest(nonbackup) if row[0] in backup_sizes]

with nonbackup_candidates.open('w', encoding='utf-8') as f:
    for size, p in nonbackup_rows:
        f.write(f'{size}\t{p}\n')

print(f'backup_candidates={len(backup_rows)} nonbackup_same_size={len(nonbackup_rows)}', flush=True)

backup_h = []
with backup_hashes.open('w', encoding='utf-8') as out:
    for i, (size, p) in enumerate(backup_rows, 1):
        print(f'hash backup {i}/{len(backup_rows)} {p}', flush=True)
        digest = sha256_file(p)
        backup_h.append((digest, size, p))
        out.write(f'{digest}\t{size}\t{p}\n')
        out.flush()

orig_by_hash = {}
with nonbackup_hashes.open('w', encoding='utf-8') as out:
    for i, (size, p) in enumerate(nonbackup_rows, 1):
        print(f'hash original {i}/{len(nonbackup_rows)} {p}', flush=True)
        digest = sha256_file(p)
        orig_by_hash.setdefault(digest, []).append(p)
        out.write(f'{digest}\t{size}\t{p}\n')
        out.flush()

verified_count = 0
verified_bytes = 0
with verified.open('w', encoding='utf-8') as out:
    for digest, size, p in backup_h:
        originals = orig_by_hash.get(digest)
        if originals:
            verified_count += 1
            verified_bytes += size
            out.write(f'{digest}\t{size}\t{p}\tMATCH\t' + ' | '.join(originals) + '\n')

print(f'verified={verified_count} bytes={verified_bytes} gib={verified_bytes/1024/1024/1024:.3f}', flush=True)

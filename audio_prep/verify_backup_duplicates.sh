#!/usr/bin/env bash
set -euo pipefail
D="${ZXF_DEDUP_DIR:-.}"
backup="$D/zhang_xuefeng_backup_duplicates_by_size.tsv"
nonbackup="$D/zhang_xuefeng_nonbackup_video_manifest.tsv"
sizes="$D/zhang_xuefeng_backup_duplicate_sizes.txt"
nonbackup_candidates="$D/zhang_xuefeng_nonbackup_same_size_candidates.tsv"
backup_hashes="$D/zhang_xuefeng_backup_duplicate_hashes.tsv"
nonbackup_hashes="$D/zhang_xuefeng_nonbackup_same_size_hashes.tsv"
verified="$D/zhang_xuefeng_verified_backup_duplicates.tsv"
awk -F "\t" "{print \$1}" "$backup" | sort -u > "$sizes"
awk -F "\t" "NR==FNR {s[\$1]=1; next} s[\$1] {print}" "$sizes" "$nonbackup" > "$nonbackup_candidates"
: > "$backup_hashes"
: > "$nonbackup_hashes"
count=0
total=$(wc -l < "$backup" | tr -d " ")
while IFS=$t read -r size path; do
  count=$((count+1))
  printf "hash backup %d/%d: %s\n" "$count" "$total" "$path" >&2
  hash=$(sha256sum -- "$path" | awk "{print \$1}")
  printf "%s\t%s\t%s\n" "$hash" "$size" "$path" >> "$backup_hashes"
done < "$backup"
count=0
total=$(wc -l < "$nonbackup_candidates" | tr -d " ")
while IFS=$t read -r size path; do
  count=$((count+1))
  printf "hash original %d/%d: %s\n" "$count" "$total" "$path" >&2
  hash=$(sha256sum -- "$path" | awk "{print \$1}")
  printf "%s\t%s\t%s\n" "$hash" "$size" "$path" >> "$nonbackup_hashes"
done < "$nonbackup_candidates"
awk -F "\t" 'NR==FNR {orig[$1]=orig[$1] ? orig[$1] " | " $3 : $3; next} ($1 in orig) {print $0 "\tMATCH\t" orig[$1]}' "$nonbackup_hashes" "$backup_hashes" > "$verified"
for f in "$backup" "$nonbackup_candidates" "$backup_hashes" "$nonbackup_hashes" "$verified"; do
  echo ---$f---
  awk -F "\t" '{c++; if ($2 ~ /^[0-9]+$/) b+=$2} END{printf "count=%d bytes=%d gib=%.3f\n", c, b, b/1024/1024/1024}' "$f"
done

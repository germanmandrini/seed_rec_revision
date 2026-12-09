#!/bin/bash
# Move finished result folders to depot and leave a link in their place.
# Copy, compare by checksum, and only then remove the original. Only move folders that
# no running job writes to or reads.
# Usage (from the repository root): bash dev_code/inventory/move_to_depot.sh results/<dir>...
set -euo pipefail
DEPOT=/depot/ciampitti/data/mandrini/seed_rec_revision_v2
cd "$(dirname "$0")/../.."
for src in "$@"; do
    src=${src%/}
    [[ $src == results/?* && $src != *..* ]] || { echo "refused: $src"; exit 1; }
    if [[ -L $src ]]; then echo "already moved: $src"; continue; fi
    [[ -d $src ]] || { echo "not a folder: $src"; exit 1; }
    dst=$DEPOT/$src
    [[ ! -e $dst ]] || { echo "destination exists: $dst"; exit 1; }
    mkdir -p "$dst"
    rsync -a "$src/" "$dst/"
    diff_list=$(rsync -ac --delete --dry-run --itemize-changes "$src/" "$dst/")
    [[ -z $diff_list ]] || { echo "copy differs, original kept: $src"; echo "$diff_list" | head; exit 1; }
    n=$(find "$src" -type f | wc -l)
    [[ $n == $(find "$dst" -type f | wc -l) ]] || { echo "file count differs: $src"; exit 1; }
    mv "$src" "$src.moved"
    ln -s "$dst" "$src"
    rm -rf -- "$src.moved"
    echo "moved $src ($n files)"
done

#!/bin/bash
# Install the NVIDIA-to-Mac transfer package into the Mac project WITHOUT overwriting anything.
#   ./install.sh /path/to/tinyhart            # copy tinyhart/* of the package into the project, then verify
#   ./install.sh /path/to/tinyhart --dry-run  # only list what would be copied / skipped / conflicting
# Every package file goes to the same relative path in the project. A file that already exists with identical
# content is skipped; one that exists with different content is a conflict and aborts the installation (nothing is
# copied). macOS bash 3.2 compatible.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="${1:?usage: install.sh /path/to/tinyhart [--dry-run]}"
DRY="${2:-}"
TARGET="$(cd "$TARGET" && pwd)"
SRC="$HERE/tinyhart"
for f in mlx_hart/validate.py reference/dump_reference.py eval/prompts.py; do
  [ -f "$TARGET/$f" ] || { echo "$TARGET does not look like the tinyhart project (no $f)"; exit 1; }
done
new=0; same=0; conflicts=""
while IFS= read -r -d '' f; do
  rel="${f#$SRC/}"
  if [ -e "$TARGET/$rel" ]; then
    if cmp -s "$f" "$TARGET/$rel"; then same=$((same + 1)); else conflicts="$conflicts\n  $rel"; fi
  else
    new=$((new + 1))
  fi
done < <(find "$SRC" -type f -print0)
echo "package files: $new new, $same already present (identical)"
if [ -n "$conflicts" ]; then
  printf "CONFLICTS (existing files with different content; nothing was copied):$conflicts\n"
  exit 2
fi
if [ "$DRY" = "--dry-run" ]; then echo "dry run: nothing copied"; exit 0; fi
# copy (never overwrite: identical files are skipped, conflicts were excluded above)
(cd "$SRC" && find . -type d -print0 | while IFS= read -r -d '' d; do mkdir -p "$TARGET/$d"; done)
(cd "$SRC" && find . -type f -print0 | while IFS= read -r -d '' f; do
   [ -e "$TARGET/$f" ] || cp -p "$f" "$TARGET/$f"; done)
chmod +x "$TARGET"/cuda/*.sh "$TARGET"/paper_figs/*.sh 2>/dev/null || true
echo "installed into $TARGET"
PY="$TARGET/.venv-ref/bin/python"; [ -x "$PY" ] || PY=python3
"$PY" "$HERE/verify_package.py" --project "$TARGET"

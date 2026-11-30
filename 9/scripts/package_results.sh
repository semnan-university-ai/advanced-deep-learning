#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { printf 'Usage: %s STAGING OUTPUT.tar.gz\n' "$0" >&2; exit 2; }
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stage="$(realpath -e -- "$1")"
archive="$(realpath -m -- "$2")"
name="${archive##*/}"
dest="${archive%/*}"
[[ -d "$stage" && -d "$dest" && "$name" =~ ^[A-Za-z0-9._-]+\.tar\.gz$ ]]
case "$archive" in "$stage"/*) printf 'Put the archive outside the staging directory.\n' >&2; exit 2;; esac
[[ ! -e "$archive" && ! -L "$archive" && ! -e "$archive.sha256" && ! -L "$archive.sha256" ]]
tmp="$(mktemp -d -- "$dest/.package.XXXXXXXX")"
trap 'rm -r -- "$tmp"' EXIT
if [[ -e "$stage/FINAL_MANIFEST.json" ]]; then
  python3 "$script_dir/generate_manifest.py" verify "$stage"
else
  python3 "$script_dir/generate_manifest.py" create "$stage"
fi
tar --sort=name --owner=0 --group=0 --numeric-owner -C "$stage" -czf "$tmp/$name" .
mkdir "$tmp/extracted"
tar -xzf "$tmp/$name" --no-same-owner -C "$tmp/extracted"
python3 "$script_dir/generate_manifest.py" verify "$tmp/extracted"
(
  cd "$tmp"
  sha256sum "$name" > "$name.sha256"
  sha256sum -c "$name.sha256"
)
ln -- "$tmp/$name" "$archive"
ln -- "$tmp/$name.sha256" "$archive.sha256"
wc -c -- "$archive"

#!/usr/bin/env bash
# Render docs/diff-chimera.pdf inside a TeX Live Docker container (no local TeX install needed).
#
# usage: docs/render.sh [--png "PAGES"]      (works from any directory)
#   --png "3 5 9"   also write docs/build/page-<N>.png for those pages (Ghostscript in the same image)
# env:   TEXLIVE_IMAGE  override the image (default: texlive/texlive:latest-small, pinned by digest)
#        DOCKER         docker binary (default: docker)
#
# Build products go to docs/build/; the final PDF is copied to docs/diff-chimera.pdf.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${TEXLIVE_IMAGE:-texlive/texlive:latest-small@sha256:e36cbf0b9561c4c975858410abe815c6df7a73e5b7b687d36cdd4a1606164cee}"
DOCKER="${DOCKER:-docker}"
MAIN="diff-chimera"

PNG_PAGES=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --png) PNG_PAGES="${2:?--png needs a page list, e.g. --png \"3 5\"}"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "render.sh: unknown argument: $1" >&2; exit 2 ;;
  esac
done

command -v "$DOCKER" >/dev/null 2>&1 || { echo "render.sh: '$DOCKER' not found" >&2; exit 1; }

run() {
  "$DOCKER" run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$DIR":/docs -w /docs "$IMAGE" "$@"
}

mkdir -p "$DIR/build"
echo "render.sh: building $MAIN.pdf with $IMAGE"
run latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error \
  -outdir=build "$MAIN.tex"

LOG="$DIR/build/$MAIN.log"
# latexmk already fails on errors; also refuse undefined references/citations left after the last pass
if grep -E "LaTeX Warning: (Reference|Citation) .* undefined|There were undefined references" "$LOG" >/dev/null; then
  grep -E "LaTeX Warning: (Reference|Citation) .* undefined" "$LOG" >&2 || true
  echo "render.sh: undefined references in $LOG" >&2
  exit 1
fi
n_over=$(grep -c "^Overfull \\\\hbox" "$LOG" || true)
[[ "$n_over" -gt 0 ]] && echo "render.sh: note: $n_over overfull hbox warning(s), see $LOG"

cp "$DIR/build/$MAIN.pdf" "$DIR/$MAIN.pdf"
pages=$(grep -oE "Output written on .* \(([0-9]+) pages" "$LOG" | grep -oE "[0-9]+ pages" | head -1 || true)
echo "render.sh: wrote $DIR/$MAIN.pdf ($pages)"

for p in $PNG_PAGES; do
  run gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r110 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 \
    -dFirstPage="$p" -dLastPage="$p" -sOutputFile="build/page-$p.png" "$MAIN.pdf"
  echo "render.sh: wrote $DIR/build/page-$p.png"
done

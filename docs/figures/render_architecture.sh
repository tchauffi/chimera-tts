#!/usr/bin/env bash
# Render docs/figures/architecture.tex to PDF and PNG in the TeX Live Docker image used by docs/render.sh.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="${1:-architecture}"   # usage: render_architecture.sh [architecture | architecture_cvae]
IMAGE="${TEXLIVE_IMAGE:-texlive/texlive:latest-small@sha256:e36cbf0b9561c4c975858410abe815c6df7a73e5b7b687d36cdd4a1606164cee}"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$DIR":/fig -w /fig "$IMAGE" sh -c \
  "latexmk -pdf -interaction=nonstopmode -halt-on-error $NAME.tex >/dev/null && gs -q -sDEVICE=png16m -r200 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -o $NAME.png $NAME.pdf && latexmk -c $NAME.tex >/dev/null"
echo "wrote $DIR/$NAME.pdf and $NAME.png"

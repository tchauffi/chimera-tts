#!/usr/bin/env bash
# Publish site/ (scripts/make_site.py) to the gh-pages branch: GitHub Pages serves it at https://tchauffi.github.io/chimera-tts/
set -euo pipefail
cd "$(dirname "$0")/.."
test -f site/index.html
tmp=$(mktemp -d)
git worktree add --detach "$tmp" >/dev/null
cd "$tmp"
git checkout --orphan gh-pages-new >/dev/null 2>&1
git rm -rqf . >/dev/null 2>&1 || true
cp -r "$OLDPWD/site/." .
git add -A
git commit -qm "Project page (scripts/make_site.py)"
git push -qf origin HEAD:gh-pages
cd "$OLDPWD"
git worktree remove --force "$tmp"
git branch -D gh-pages-new >/dev/null 2>&1 || true
echo "-> https://tchauffi.github.io/chimera-tts/"

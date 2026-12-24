#!/bin/sh
# Put the committed app/ folder online (GitHub Pages serves the gh-pages branch).
set -e
cd "$(dirname "$0")/.."
git push origin "$(git subtree split --prefix app HEAD)":refs/heads/gh-pages --force

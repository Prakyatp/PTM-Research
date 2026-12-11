#!/bin/bash
# Rebuild Capstone_report_full.pdf from .reportbuild/report.html using headless Chrome.
# Run from the capstone project root:
#
#   bash .reportbuild/build.sh
#
# No LaTeX / pandoc required. Only macOS Google Chrome.
set -euo pipefail

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
HTML="$(cd "$(dirname "$0")" && pwd)/report.html"
OUT="$(cd "$(dirname "$0")/.." && pwd)/Capstone_report_full.pdf"

[ -x "$CHROME" ] || { echo "Chrome not found at: $CHROME"; exit 1; }
[ -f "$HTML" ] || { echo "Missing: $HTML"; exit 1; }

"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
    --virtual-time-budget=5000 \
    --print-to-pdf="$OUT" \
    "file://$HTML" 2>/dev/null

echo "Wrote: $OUT"
ls -lh "$OUT"

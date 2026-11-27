#!/usr/bin/env bash
# KataGo v1.18.2 (CUDA 13.2 build) and the HumanSL model b18c384nbt-humanv0 from the official KataGo releases (sha256 checked),
# unpacked to $AICUP_GO_ROOT/ext/katago/{squashfs-root/usr/bin/katago, b18c384nbt-humanv0.bin.gz}.  Used by Task 1 step S4
# (external/humansl/annotate*.py) and by Phase 3 of Task 2.  URLs / sha256: configs/weights_source.json.
# usage: bash external/katago/download.sh
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"; cd "$AICUP_GO_ROOT"
for k in katago_zip katago_humansl_model; do
  url=$(cfg weights_source.json "d['third_party']['$k']['url']"); sha=$(cfg weights_source.json "d['third_party']['$k']['sha256']"); dst=$(cfg weights_source.json "d['third_party']['$k']['dest']")
  mkdir -p "$(dirname "$dst")"; [ -f "$dst" ] || curl -fsSL --retry 5 -o "$dst" "$url"
  echo "$sha  $dst" | sha256sum -c -
done
cd ext/katago
if [ ! -x squashfs-root/usr/bin/katago ]; then unzip -o -q katago-v1.18.2-cuda13.2-cudnn9.24.0-linux-x64.zip; chmod +x katago; ./katago --appimage-extract > /dev/null; fi
ls -l squashfs-root/usr/bin/katago b18c384nbt-humanv0.bin.gz

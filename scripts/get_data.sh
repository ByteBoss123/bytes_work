#!/usr/bin/env bash
# MIND-small (Microsoft News Dataset). Microsoft's blob host was unreachable from the build machine,
# so the zips come from a public GitHub mirror and are checked against fixed SHA-256 hashes.
set -euo pipefail
mkdir -p data && cd data
for s in train dev; do
  [ -f MINDsmall_$s.zip ] || curl -sSLo MINDsmall_$s.zip \
    https://github.com/TECHIE-TITAN/IRE-Assignment-News-Recommender/raw/main/data/MINDsmall_$s.zip
done
cat > SHA256SUMS <<'H'
a966e5138ad103376e9817e02395719bf1c62ec56e6e98c30d46fbb991a7fafa  MINDsmall_train.zip
b315cde1c9b9d45008b5a7c4b2e1f87647659f09f74892ae3899c0005d5d6155  MINDsmall_dev.zip
H
sha256sum -c SHA256SUMS
unzip -qo MINDsmall_train.zip -d train && unzip -qo MINDsmall_dev.zip -d dev

#!/bin/sh
set -eu
ROOT=https://raw.githubusercontent.com/Marxist-Leninist/agi-counts/49610d5e8aa69420460307c35367857bf2a47db4/releases/attention-2026-12-03
curl -fsSL "$ROOT/counts.py" -o counts.py
curl -fsSL "$ROOT/SHA256SUMS" -o pinned-input-sha.txt
grep -E '  counts.py$' pinned-input-sha.txt | sha256sum -c
curl -fsSL "$ROOT/checkpoints/tinyshakespeare-512k.cnt1.gz" -o model.cnt1.gz
echo 'aa23eabef08eabb175d71b811cfddc0d557e538cba4f69900d54ce44d24269f6  model.cnt1.gz'|sha256sum -c
gzip -dc model.cnt1.gz > model.cnt1
echo 'b8268e21d73884ef4dd15c38a99515051020af6857ddc1b7e9f159372eaaf04c  model.cnt1'|sha256sum -c
curl -fsSL 'https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt' -o input.txt
echo '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed  input.txt'|sha256sum -c

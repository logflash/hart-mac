#!/bin/zsh
# Download the pinned tectonic (0.17.0, Apple Silicon) used to build report/main.pdf into tools/.
set -e
cd "$(dirname "$0")/.."
mkdir -p tools
curl -sL -o /tmp/tectonic.tgz "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-aarch64-apple-darwin.tar.gz"
tar xzf /tmp/tectonic.tgz -C tools && tools/tectonic --version

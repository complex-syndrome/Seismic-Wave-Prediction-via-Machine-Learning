#!/usr/bin/env sh

# FYI:
# - Features will take a substantial time to generate
# - This script Implicitly determines path is out/ if $1 does not exist
p="${1:-out}"
rm -rf "$p"/.cache

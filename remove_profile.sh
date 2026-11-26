#!/usr/bin/env sh

# FYI:
# - This is used to use other profiles as templates to build new once as...
# - Features and hyperparam will take a substantial time to generate
# - This script Implicitly determines path is out/ if $1 does not exist
# - Copy errors can be safely ignored if it's regarding "not found errors"
if [ -n "$1" ] && [ "$1" != "-h" ]; then
	p="${2:-out}"
	rm -r $p/.cache/$1
	rm -r $p/.raw/$1
	rm -r $p/plot/$1
	rm -r $p/submission/$1
	rm -r $p/tune/$1

else
	echo "Usage:"
	echo "1. Profile to delete"
	echo "2. Out directory (Default: ./out/)"
	exit 1
fi

rm -rf "$p"/.cache

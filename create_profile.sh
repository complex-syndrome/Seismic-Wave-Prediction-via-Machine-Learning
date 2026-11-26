#!/usr/bin/env sh

# FYI:
# - This is used to use other profiles as templates to build new once as...
# - Features and hyperparam will take a substantial time to generate
# - This script Implicitly determines path is out/ if $1 does not exist
# - Copy errors can be safely ignored if it's regarding "not found errors"
if [ -n "$1" ] && [ "$1" != "-h" ] && [ -n "$2" ]; then
	p="${3:-out}"
	cp -r $p/.cache/$1 $p/.cache/$2
	cp -r $p/.raw/$1 $p/.raw/$2
	cp -r $p/plot/$1 $p/plot/$2
	cp -r $p/submission/$1 $p/submission/$2
	cp -r $p/tune/$1 $p/tune/$2

else
	echo "Usage:"
	echo "1. Profile template (from)"
	echo "2. New profile (to)"
	echo "3. Out directory (Default: ./out/)"
	exit 1
fi

#!/usr/bin/env sh

# Deletes a profile
if [ -n "$1" ] && [ "$1" != "-h" ]; then
	p="${2:-out}"
	rm -r $p/.cache/$1
	rm -r $p/plot/$1
	rm -r $p/submission/$1
	rm -r $p/tune/$1

else
	echo "Usage:"
	echo "1. Profile to delete"
	echo "2. Out directory (Default: ./out/)"
	exit 1
fi

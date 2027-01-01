#!/bin/bash
# get.sh kernel file outdir : one output file of a public notebook
mkdir -p "$3"; timeout 100 kaggle -W kernels output "$1" -p "$3" --file-pattern "$2" -q 2>&1 | grep -v -E 'Warning|^$' | tail -1

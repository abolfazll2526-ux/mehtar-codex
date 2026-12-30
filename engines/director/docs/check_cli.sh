#!/bin/bash
set -eu
check(){
  expect=$1
  shift
  echo "+ mehtar $*"
  rc=0
  mehtar "$@" || rc=$?
  echo "exit=$rc"
  test "$rc" = "$expect"
}
check 0 --version
check 1 preflight --input-root "$1" --output-root workspace/phase0
check 1 status
check 1 verify-manifest --manifest workspace/phase0/input_manifest.json
for c in analyze compare-takes propose-cuts export evaluate; do check 2 "$c"; done

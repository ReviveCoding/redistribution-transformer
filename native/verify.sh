#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ "$#" = 0 ]; then set -- P; fi
exec bash ../verify.sh --frozen "$@"

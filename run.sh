#!/usr/bin/env bash
set -e

case "${1:-run}" in
  setup)
    make -f run.mk load-image
    ;;
  run)
    make -f run.mk submit
    ;;
  ui)
    make -f run.mk ui
    ;;
  watch)
    make -f run.mk watch
    ;;
  logs)
    make -f run.mk logs
    ;;
  *)
    echo "Usage: ./run.sh [setup|run|ui|watch|logs]"
    exit 1
    ;;
esac

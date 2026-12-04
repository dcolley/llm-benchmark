#!/usr/bin/env bash
# Stops (does not remove) whichever Qwen4 container is running.
for n in qwen4-35b-a3b-sglang-dflash2 qwen4-35b-a3b-sglang; do
  docker ps --format '{{.Names}}' | grep -qx "$n" && docker stop "$n"
done

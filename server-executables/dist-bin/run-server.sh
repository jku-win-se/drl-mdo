#!/usr/bin/env bash
# Start the RL environment server (learnapi.MultiModelEnvServer) from the bundle.
#
# Usage: run-server.sh --case <cra|slb|scrum> --n_envs N --models_path DIR [--val_models_path DIR]
#                      [--test_models_path DIR] [--eval_envs K] [--env_assignment fixed|cycle]
#                      --out_path NAME --port P
# The server loads its rules from transformations/ next to this bundle's bin/ and writes its logs
# under the bundle folder. Pass absolute model paths. JAVA_BIN and JAVA_OPTS as for run-tuning.sh.
set -euo pipefail

DIST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIST"
exec "${JAVA_BIN:-java}" ${JAVA_OPTS:-} -cp "$DIST/classes:$DIST/lib/*" learnapi.MultiModelEnvServer "$@"

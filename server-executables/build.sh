#!/usr/bin/env bash
# Compile the RL environment server from the MOMoT2 sources into server-executables/build/.
#
# Usage: build.sh [--frozen-rules] [--dist]
#   --frozen-rules   keep the transformation rules in RULES_DIR instead of copying MOMoT2's
#   --dist           also write a portable bundle to DIST_DIR and pack it as momot-dist-<commit>.tar.gz:
#                    the build, the case folders for EA/Q-learning runs (bin/run-tuning.sh) and the
#                    server (bin/run-server.sh). Running it needs only a JDK 17+, no Eclipse.
#
# Output:
#   build/classes/   compiled server and case-study classes
#   build/lib/       third-party jars (MOMoT2 libs plus EMF, Henshin and OCL from Eclipse)
#   build/VERSION    MOMoT2 commit and dirty flag the build came from
#   transformations/ the Henshin rules of the three cases, copied from MOMoT2's example bundles;
#                    the server loads them relative to its working directory (server-executables/)
#
# The result is self-contained, so build/ and transformations/ can be copied to a machine
# without Eclipse.
#
# Settings, from .env or the environment:
#   JAVA_BIN         path to the java binary (javac must sit next to it)
#   ECLIPSE_PLUGINS  plugins/ folder of an Eclipse Modeling install with Henshin
#   MOMOT_ROOT       MOMoT2 checkout (branch with examples/org.learnapi)
#   BUILD_DIR        output folder (default: server-executables/build)
#   RULES_DIR        folder the rules are copied to (default: server-executables/transformations)
#   DIST_DIR         bundle folder for --dist (default: server-executables/dist)
set -euo pipefail

FROZEN_RULES=false
MAKE_DIST=false
for arg in "$@"; do
  case "$arg" in
    --frozen-rules) FROZEN_RULES=true ;;
    --dist) MAKE_DIST=true ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
[[ -f "$ROOT/.env" ]] && { set -a; source "$ROOT/.env"; set +a; }

: "${ECLIPSE_PLUGINS:?Set ECLIPSE_PLUGINS in .env to the plugins/ folder of an Eclipse Modeling install}"
[[ -d "$ECLIPSE_PLUGINS" ]] || { echo "Error: ECLIPSE_PLUGINS not found: $ECLIPSE_PLUGINS" >&2; exit 1; }
: "${MOMOT_ROOT:?Set MOMOT_ROOT in .env to the MOMoT2 checkout}"
[[ -d "$MOMOT_ROOT/examples/org.learnapi" ]] || {
  echo "Error: $MOMOT_ROOT has no examples/org.learnapi (wrong path or branch?)" >&2; exit 1; }

JAVAC="javac"
if [[ -n "${JAVA_BIN:-}" ]]; then
  JAVAC="$(dirname "$JAVA_BIN")/javac"
fi
command -v "$JAVAC" >/dev/null || { echo "Error: javac not found: $JAVAC" >&2; exit 1; }

BUILD="${BUILD_DIR:-$SCRIPT_DIR/build}"
RULES="${RULES_DIR:-$SCRIPT_DIR/transformations}"
TMP="$BUILD.tmp"
rm -rf "$TMP"
mkdir -p "$TMP/classes" "$TMP/lib"

M="$MOMOT_ROOT"
SOURCE_DIRS=(
  "$M/plugins/at.ac.tuwien.big.moea/src"
  "$M/plugins/at.ac.tuwien.big.momot.core/src"
  "$M/plugins/at.ac.tuwien.big.momot.learn/src"
  "$M/examples/at.ac.tuwien.big.momot.examples.cra/src"
  "$M/examples/at.ac.tuwien.big.momot.examples.cra/src-gen"
  "$M/examples/org.scrum/src"
  "$M/examples/org.scrum/src-gen"
  "$M/examples/org.scrum/xtend-gen"
  "$M/examples/at.ac.tuwien.big.momot.examples.stack/src"
  "$M/examples/at.ac.tuwien.big.momot.examples.stack/src-gen"
  "$M/examples/at.ac.tuwien.big.momot.examples.stack/xtend-gen"
  "$M/examples/org.learnapi/src"
)

# Jars the plugins' Bundle-ClassPath lists (MOEA Framework 5.1 and its dependencies, org.json).
REPO_JARS=(
  "$M/plugins/at.ac.tuwien.big.moea/lib/"*.jar
  "$M/plugins/at.ac.tuwien.big.momot.learn/lib/"*.jar
)

# Rules of the three cases: source in MOMoT2 -> file name in RULES_DIR.
RULE_FILES=(
  "$M/examples/at.ac.tuwien.big.momot.examples.cra/transformations/architecture.henshin"
  "$M/examples/org.scrum/transformations/sprint-mutation2.henshin"
  "$M/examples/at.ac.tuwien.big.momot.examples.stack/model/stack.henshin"
)

# Eclipse bundles by symbolic name; the newest version of each is used.
ECLIPSE_BUNDLES=(
  org.eclipse.core.runtime org.eclipse.core.jobs org.eclipse.core.contenttype
  org.eclipse.core.resources org.eclipse.equinox.common org.eclipse.equinox.registry
  org.eclipse.equinox.preferences org.eclipse.equinox.app org.eclipse.osgi
  org.eclipse.emf.common org.eclipse.emf.ecore org.eclipse.emf.ecore.xmi
  org.eclipse.emf.ecore.change org.eclipse.emf.edit
  org.eclipse.emf.henshin.model org.eclipse.emf.henshin.interpreter
  org.eclipse.emf.henshin.statespace
  org.eclipse.ocl org.eclipse.ocl.common org.eclipse.ocl.ecore lpg.runtime.java
  org.eclipse.xtend.lib org.eclipse.xtend.lib.macro org.eclipse.xtext.xbase.lib
  org.apache.commons.lang javax.annotation org.jsoup
)

for jar in "${REPO_JARS[@]}"; do
  cp "$jar" "$TMP/lib/"
done

for bundle in "${ECLIPSE_BUNDLES[@]}"; do
  jar="$(ls "$ECLIPSE_PLUGINS/${bundle}_"*.jar 2>/dev/null | sort -V | tail -n 1 || true)"
  if [[ -z "$jar" ]]; then
    echo "Error: bundle $bundle not found in $ECLIPSE_PLUGINS" >&2
    exit 1
  fi
  cp "$jar" "$TMP/lib/"
  # Bundles can nest jars, e.g. Henshin's nashorn-core, which modern JDKs no longer ship.
  (cd "$TMP/lib" && unzip -qqjo "$jar" 'lib/*.jar' 2>/dev/null || true)
done

CP="$(printf '%s:' "$TMP"/lib/*.jar)"

SOURCES="$TMP/sources.txt"
for dir in "${SOURCE_DIRS[@]}"; do
  [[ -d "$dir" ]] && find "$dir" -name '*.java'
done > "$SOURCES"

echo "Compiling $(wc -l < "$SOURCES") source files with $("$JAVAC" -version 2>&1)..."
"$JAVAC" --release 17 -nowarn -proc:none -encoding UTF-8 -Xlint:none -Xmaxerrs 200 \
  -cp "$CP" -d "$TMP/classes" @"$SOURCES"

# Resources next to the sources (e.g. Xtend-generated data, model files).
for dir in "${SOURCE_DIRS[@]}"; do
  [[ -d "$dir" ]] || continue
  (cd "$dir" && find . -type f ! -name '*.java' ! -name '*.xtend' ! -name '*._trace' ! -name 'desktop.ini' \
    -exec cp --parents {} "$TMP/classes/" \;)
done

# Service registrations (Henshin's JavaScript engine lookup).
mkdir -p "$TMP/classes/META-INF/services"
cp "$M/plugins/at.ac.tuwien.big.momot.core/META-INF/services/"* "$TMP/classes/META-INF/services/"

{
  echo "momot2 $(git -C "$M" rev-parse HEAD) $(git -C "$M" branch --show-current)"
  git -C "$M" status --porcelain --untracked-files=no | grep -q . && echo dirty || echo clean
  if $FROZEN_RULES; then echo "rules frozen"; else echo "rules momot2"; fi
} > "$TMP/VERSION"

rm -f "$SOURCES"
rm -rf "$BUILD"
mv "$TMP" "$BUILD"
echo "Built $BUILD ($(ls "$BUILD/lib" | wc -l) jars)."

if $FROZEN_RULES; then
  echo "Kept the rules in $RULES (--frozen-rules)."
else
  mkdir -p "$RULES"
  for rule in "${RULE_FILES[@]}"; do
    cp "$rule" "$RULES/"
  done
  echo "Copied the MOMoT2 rules to $RULES."
fi

if $MAKE_DIST; then
  DIST="${DIST_DIR:-$SCRIPT_DIR/dist}"
  rm -rf "$DIST"
  mkdir -p "$DIST/cases/cra/problem" "$DIST/cases/cra/transformations" "$DIST/cases/sp/model" \
    "$DIST/cases/sp/transformations" "$DIST/cases/slb/model/model" "$DIST/transformations" "$DIST/bin"
  cp -r "$BUILD/classes" "$BUILD/lib" "$BUILD/VERSION" "$DIST/"
  # Case folders: the working directories of the tuning mains (they read problem/ or model/ and
  # transformations/ relative to it, and write output/tuning/).
  cp "$M/examples/at.ac.tuwien.big.momot.examples.cra/problem/"*.xmi "$DIST/cases/cra/problem/"
  cp "$M/examples/at.ac.tuwien.big.momot.examples.cra/transformations/architecture.henshin" "$DIST/cases/cra/transformations/"
  cp "$M/examples/org.scrum/model/"*.xmi "$DIST/cases/sp/model/"
  cp "$M/examples/org.scrum/transformations/sprint-mutation2.henshin" "$DIST/cases/sp/transformations/"
  # The stack example loads its units and models relative to model/, so its instances are in model/model/.
  cp "$M/examples/at.ac.tuwien.big.momot.examples.stack/model/stack.henshin" "$DIST/cases/slb/model/"
  cp "$M/examples/at.ac.tuwien.big.momot.examples.stack/model/model/"*.xmi "$DIST/cases/slb/model/model/"
  # Rules of the server, which runs from DIST.
  cp "$RULES/"*.henshin "$DIST/transformations/"
  cp "$SCRIPT_DIR/dist-bin/"*.sh "$DIST/bin/"
  chmod +x "$DIST/bin/"*.sh
  TARBALL="$SCRIPT_DIR/momot-dist-$(git -C "$M" rev-parse --short HEAD).tar.gz"
  tar -czf "$TARBALL" -C "$(dirname "$DIST")" "$(basename "$DIST")"
  echo "Bundle in $DIST, packed as $TARBALL ($(du -h "$TARBALL" | cut -f1))."
fi

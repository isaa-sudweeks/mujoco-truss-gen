#!/usr/bin/env bash
# Download MuJoCo's official WebAssembly build into a catalog folder, for the robot pages.
# Keep the version equal to the mujoco pin in pyproject.toml.
#
#     tools/fetch_browser_mujoco.sh CATALOG_DIR
set -euo pipefail

version=3.8.1
sha512=b8821471d0071b8f0dd940662ff88bb81a00c47d716d3b3f1da26d8507797ae2ef938e29f62bc9e7009cf88b27aa0b2da42766099020c76975586c05cb112b4d
target="${1:?usage: $0 CATALOG_DIR}/vendor/mujoco"

archive="$(mktemp)"
trap 'rm -f "$archive"' EXIT
curl -sSfL "https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-$version.tgz" -o "$archive"
echo "$sha512  $archive" | sha512sum --check --quiet
mkdir -p "$target"
tar -xzf "$archive" -C "$target" --strip-components=1 package/mujoco.js package/mujoco.wasm
echo "MuJoCo $version for the browser is in $target"

#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
upstream=${1:?Pass a dedicated directory for the upstream ApET checkout}
rev=655f5c299eea44fa5768ef1d709d7c0eb91679da
if [[ ! -e "$upstream" ]]; then
    git clone --no-checkout https://github.com/Maqkccx/ApET.git "$upstream"
    git -C "$upstream" checkout --detach "$rev"
fi
[[ "$(git -C "$upstream" rev-parse HEAD)" == "$rev" ]]
if git -C "$upstream" apply --check "$here/mask-device.patch" 2>/dev/null; then
    git -C "$upstream" apply "$here/mask-device.patch"
fi
(cd "$upstream" && sha256sum --check "$here/native-sources.sha256")
uv sync --project "$here" --frozen --python 3.10.18

#!/usr/bin/env bash
[ -n "$BASH_VERSION" ] || exec bash "$0" "$@"
set -euo pipefail

base='https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1'
dest=${CANN9_INSTALLERS:-/data/cann921_installers}
manifest="$(dirname "${BASH_SOURCE[0]}")/cann921.sha256"
if [[ $# == 0 ]]; then set -- toolkit 910b-ops nnal; fi
mkdir -p "$dest"
for component in "$@"; do
    name="Ascend-cann-${component}_9.2.1_linux-aarch64.run"
    sha=$(awk -v file="$name" '$2 == file {print $1}' "$manifest")
    [[ $sha =~ ^[0-9a-f]{64}$ ]] || { echo "找不到校验值 $name" >&2; exit 1; }
    file="$dest/$name"
    if [[ ! -e "$file" ]]; then
        echo "下载 $name"
        curl -fSL --retry 3 --connect-timeout 30 -C - -o "$file.part" "$base/$name" </dev/null
        printf '%s  %s\n' "$sha" "$file.part" | sha256sum -c -
        mv -T "$file.part" "$file"
    else
        printf '%s  %s\n' "$sha" "$file" | sha256sum -c -
    fi
done
echo "CANN 9.2.1 安装包校验通过，目录 $dest"

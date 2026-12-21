#!/bin/bash
# Build fastdem_replay against the FastDEM the robot runs: eetmie/FastDEM at the commit native_stack/ros2 pins
# (upstream 5cd3e25 plus the core fixes: pinned nanoGrid, scan-time map stamps, no stray (0,0,0) raster points).
# usage: build_fastdem.sh [WORK_DIR]   needs cmake, g++, Eigen3, yaml-cpp, spdlog, fmt
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
w=${1:-$here/.fastdem}
commit=9958658722cf93487902c33dcc8d0c96f985c935  # keep equal to native_stack/ros2/README.md
if [ ! -d "$w/FastDEM" ]; then
  git clone -q https://github.com/eetmie/FastDEM.git "$w/FastDEM"
  git -C "$w/FastDEM" checkout -q "$commit"
fi
if [ "$(git -C "$w/FastDEM" rev-parse HEAD)" != "$commit" ] || [ -n "$(git -C "$w/FastDEM" status --porcelain)" ]; then
  echo "$w/FastDEM is not a clean eetmie/FastDEM $commit (an older upstream + patch build?): remove $w and run again" >&2
  exit 1
fi
f=$w/FastDEM/fastdem b=$w/build
cmake -S "$f" -B "$b" -DCMAKE_BUILD_TYPE=Release -DFASTDEM_BUILD_EXAMPLES=OFF -DFASTDEM_BUILD_TOOLS=OFF >/dev/null
cmake --build "$b" -j"$(nproc)" >/dev/null
g++ -O3 -std=c++17 -I/usr/include/eigen3 -I"$f/include" -I"$f/lib/nanoPCL/include" \
  -I"$b/_deps/nanogrid-src/include" "$here/fastdem_replay.cpp" "$b/libfastdem.a" \
  "$b/_deps/nanogrid-build/libnanoGrid.a" -lyaml-cpp -lspdlog -lfmt -o "$here/fastdem_replay"
echo "built $here/fastdem_replay"

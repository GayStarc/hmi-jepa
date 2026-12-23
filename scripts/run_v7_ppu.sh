#!/usr/bin/env bash
# Run from the repository root with the editable installation active.
set -euo pipefail
export PPU_SDK="${PPU_SDK:-/usr/local/PPU_SDK}" PPU_HOME="${PPU_HOME:-/usr/local/PPU_SDK}"
export PATH="$PPU_SDK/bin:$PPU_SDK/ppu-smi/bin:$PATH"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" LP_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
out=runs/v7_unified
mkdir -p "$out/logs"
module=hmi_jepa.pipelines.benchmark_v7
python -m "$module" --prepare
# At most one benchmark process holds each device during timing.
queue() {
    export CUDA_VISIBLE_DEVICES="$1"
    shift
    for job in "$@"; do
        echo "PPU $CUDA_VISIBLE_DEVICES starting $job"
        python -u -m "$module" --job "${job%-*}" "${job##*-}" >"$out/logs/$job" 2>&1
    done
}
queue 0 gain_reach-0 contact_push-1 wall_bounce-2 cube_push-0 scene_drawer-1 &
p0=$!
queue 1 gain_reach-1 contact_push-2 cube_push-1 scene_button-0 &
p1=$!
queue 2 gain_reach-2 wall_bounce-0 cube_push-2 scene_button-1 &
p2=$!
queue 3 contact_push-0 wall_bounce-1 scene_drawer-0 scene_drawer-2 scene_button-2 &
p3=$!
failed=0
for pid in "$p0" "$p1" "$p2" "$p3"; do
    wait "$pid" || failed=1
done
if ((failed)); then
    echo "Benchmark job failed. See $out/logs." >&2
    exit 1
fi
python -m "$module" --publish

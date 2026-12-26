#!/usr/bin/env bash
# Build the standalone Qwen4 shader bundle from this checkout, without installing files.
set -euo pipefail
out=${1:?Usage: qwen4_vulkan_shaders.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")/../../zig/kernels/vulkan"
compile() {
    local image=$1 source=$2
    shift 2
    "${GLSLANG:-glslangValidator}" -V --target-env vulkan1.2 -S comp "$@" -o "$out/$image.spv" "$source.comp"
    "${SPIRV_VAL:-spirv-val}" --target-env vulkan1.2 "$out/$image.spv"
}
compile dense qwen4_bf16_projection
compile mlx_affine4 qwen4_mlx_affine4
for op in sum norm mix activation writeback swiglu; do compile "hc_$op" qwen4_hc "-DQ4_HC_${op^^}"; done
compile ple_gate qwen4_ple -DQ4_PLE_GATE
compile ple_gate_shuffle qwen4_ple -DQ4_PLE_GATE -DQ4_PLE_SHUFFLE
compile ple_conv qwen4_ple -DQ4_PLE_CONV
for op in prepare recurrence output; do compile "gdn_$op" qwen4_gdn "-DQ4_GDN_${op^^}"; done
for op in prepare pool score select parts merge; do compile "qsa_$op" qwen4_qsa "-DQ4_QSA_${op^^}"; done
compile tfq6_prepare_bf16 tfq6_a8_prepare
compile tfq6_prepare_f32 tfq6_a8_prepare -DACT_F32
compile tfq6_project_bf16 tfq6_a8_project -DOUT_BF16
compile tfq6_project_f32 tfq6_a8_project
compile route qwen4_moe -DQWEN4_ROUTE
compile mix qwen4_moe -DQWEN4_MIX
compile expert_act qwen4_moe -DQWEN4_TFQ6_SWIGLU
for op in finite_logits argreduce_chunk argreduce_combine; do compile "$op" "$op"; done

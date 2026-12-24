//! tf_sq_glu's and tf_sq_nrm's launches (core/simd_qmm_fused.zig), the norm compiled for 5,120 inputs.
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "simd_qmm fused tf_sq_glu_8_1_1", .threads = 256, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_8_1_2", .threads = 256, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_8_2_1", .threads = 64, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_8_2_2", .threads = 64, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_16_1_1", .threads = 256, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_16_1_2", .threads = 256, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_16_2_1", .threads = 128, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_16_2_2", .threads = 128, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_32_1_1", .threads = 256, .tg_memory = 9728 },
    .{ .name = "simd_qmm fused tf_sq_glu_32_1_2", .threads = 256, .tg_memory = 19456 },
    .{ .name = "simd_qmm fused tf_sq_nrm_8_1_1", .threads = 256, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_8_1_2", .threads = 256, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_8_2_1", .threads = 64, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_8_2_2", .threads = 64, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_16_1_1", .threads = 256, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_16_1_2", .threads = 256, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_16_2_1", .threads = 128, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_16_2_2", .threads = 128, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_32_1_1", .threads = 256, .tg_memory = 9856 },
    .{ .name = "simd_qmm fused tf_sq_nrm_32_1_2", .threads = 256, .tg_memory = 19584 },
};

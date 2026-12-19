//! ESPA/LUMI 4 KiB-aligned inclusive GPU/Host/SSD expert streaming, 1-anchor/layer eviction, and wave prefill.

pub const aligned_row = @import("aligned_row.zig");
pub const inclusive_cache = @import("inclusive_cache.zig");
pub const wave_prefill = @import("wave_prefill.zig");

pub const BankDescriptor = aligned_row.BankDescriptor;
pub const ExpertRowEntry = aligned_row.ExpertRowEntry;
pub const NativeDtype = aligned_row.NativeDtype;
pub const PackedRow = aligned_row.PackedRow;
pub const RawBankInput = aligned_row.RawBankInput;
pub const RowError = aligned_row.RowError;
pub const page_align = aligned_row.page_align;
pub const packExpertRow = aligned_row.packExpertRow;
pub const verifyAndExtractBank = aligned_row.verifyAndExtractBank;

pub const CacheError = inclusive_cache.CacheError;
pub const Config = inclusive_cache.Config;
pub const DecodePlan = inclusive_cache.DecodePlan;
pub const ExpertKey = inclusive_cache.ExpertKey;
pub const InclusiveExpertCache = inclusive_cache.InclusiveExpertCache;
pub const Stats = inclusive_cache.Stats;

pub const AlternatingFence = wave_prefill.AlternatingFence;
pub const WaveError = wave_prefill.WaveError;
pub const WaveSchedule = wave_prefill.WaveSchedule;
pub const WaveSlice = wave_prefill.WaveSlice;
pub const planChunkWaves = wave_prefill.planChunkWaves;

test {
    _ = @import("espa_expert_stream_test.zig");
}

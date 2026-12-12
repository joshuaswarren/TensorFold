// Slot steps preserve parent-state arithmetic while visiting the largest child last and recycling dead ancestors.
struct TfDeltaSlotStep { uint row; int read_slot; int write_slot; };
// SLOTS register slots: a chain needs one, a tree its peak of live branch states; fewer slots, fewer selects a node.
template <uint SLOTS>
kernel void tf_delta_gdn_tree_slots(device const bfloat* query [[buffer(0)]],
                         device const bfloat* key [[buffer(1)]],
                         device const bfloat* value [[buffer(2)]],
                         device const float* decay [[buffer(3)]],
                         device const bfloat* mixing [[buffer(4)]],
                         device const float* committed [[buffer(5)]],
                         device const int* parents [[buffer(6)]],
                         device const TfDeltaSegment* segments [[buffer(7)]],
                         constant TfDeltaParams& p [[buffer(8)]],
                         device bfloat* output [[buffer(9)]],
                         device float* snapshots [[buffer(10)]],
                         device const TfDeltaSlotStep* steps [[buffer(11)]],
                         device float* advanced [[buffer(12)]],
                         device float* before [[buffer(13)]],
                         uint3 position [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint segment_index = position.z / p.nv, head = position.z % p.nv;
  const uint dimension = position.y, key_head = head / (p.nv / p.nk);
  const TfDeltaSegment span = segments[segment_index];
  const uint state_stride = p.nv * p.dv * p.dk;
  const uint column = (head * p.dv + dimension) * p.dk + lane * 4;
  float4 root;
  for (uint part = 0; part < 4; ++part) root[part] = committed[span.state_slot * state_stride + column + part];
  float4 kept[SLOTS];
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < SLOTS; ++j) kept[j] = 0.0f;
  float4 last = root;
  for (uint at = 0; at < span.rows; ++at) {
    const TfDeltaSlotStep step = steps[span.first + at];
    float4 s = root;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < SLOTS; ++j) if (int(j) == step.read_slot) s = kept[j];
    s = tf_delta_tree_node(s, query, key, value, decay, mixing, p, output, step.row, head, key_head, dimension, lane);
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < SLOTS; ++j) if (int(j) == step.write_slot) kept[j] = s;
    last = s;
  }
  // `advanced` aliases `committed`: each thread rewrites only the words it read
  if (p.advance != 0 && span.rows == 1)
    for (uint part = 0; part < 4; ++part) {
      const uint at = span.state_slot * state_stride + column + part;
      before[at] = root[part];
      advanced[at] = last[part];
    }
}
#define TF_TREE_SLOTS(N) template [[host_name("tf_delta_gdn_tree_slots_" #N)]] kernel void tf_delta_gdn_tree_slots<N>(device const bfloat*, device const bfloat*, device const bfloat*, device const float*, device const bfloat*, device const float*, device const int*, device const TfDeltaSegment*, constant TfDeltaParams&, device bfloat*, device float*, device const TfDeltaSlotStep*, device float*, device float*, uint3, uint);
TF_TREE_SLOTS(1)
TF_TREE_SLOTS(2)
TF_TREE_SLOTS(4)
TF_TREE_SLOTS(8)
TF_TREE_SLOTS(16)

// The slot scan for 128-wide heads, 4 value columns a simdgroup; a flow word holds a row and slots to restore and save.
template <uint SLOTS>
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_delta_gdn_columns(device const vec<bfloat, 4>* query [[buffer(0)]],
                                 device const vec<bfloat, 4>* key [[buffer(1)]],
                                 device const bfloat* value [[buffer(2)]],
                                 device const float* decay [[buffer(3)]],
                                 device const bfloat* mixing [[buffer(4)]],
                                 device const float4* committed [[buffer(5)]],
                                 device const TfDeltaSegment* segments [[buffer(6)]],
                                 constant TfDeltaParams& p [[buffer(7)]],
                                 device bfloat* output [[buffer(8)]],
                                 device const uint* flows [[buffer(9)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 kept[SLOTS][4][32];
  const uint head = group.z % p.nv, first = group.y * 4, key_head = head / (p.nv / p.nk);
  const TfDeltaSegment span = segments[group.z / p.nv];
  float4 s[4];
  _Pragma("clang loop unroll(full)")
  for (uint k = 0; k < 4; k++) s[k] = committed[(span.state_slot * p.nv * p.dv + head * p.dv + first + k) * 32 + lane];
  for (uint at = 0; at < span.rows; at++) {
    const uint flow = flows[span.first + at], row = flow & 0xffffu;
    if (SLOTS > 1) {
      const uint restore = (flow >> 16) & 0xffu;
      if (restore != 0) {
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < 4; k++) s[k] = kept[restore - 1][k][lane];
      }
    }
    const uint cell = row * p.nv + head, key_at = (row * p.nk + key_head) * 32 + lane;
    const float forget = decay[cell], mix = float(mixing[cell]);
    const float4 ki = float4(key[key_at]), qi = float4(query[key_at]);
    const float4 incoming = float4(*(device const vec<bfloat, 4>*)(value + cell * p.dv + first));
    float4 results;
    _Pragma("clang loop unroll(full)")
    for (uint k = 0; k < 4; k++) {
      float4 t = s[k];
      float remembered = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint part = 0; part < 4; part++) {
        t[part] = t[part] * forget;
        remembered += t[part] * ki[part];
      }
      remembered = simd_sum(remembered);
      const float correction = (incoming[k] - remembered) * mix;
      float result = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint part = 0; part < 4; part++) {
        t[part] = t[part] + ki[part] * correction;
        result += t[part] * qi[part];
      }
      s[k] = t;
      results[k] = simd_sum(result);
    }
    if (lane == 0) *(device vec<bfloat, 4>*)(output + cell * p.dv + first) = vec<bfloat, 4>(results);
    if (SLOTS > 1) {
      const uint save = flow >> 24;
      if (save != 0) {
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < 4; k++) kept[save - 1][k][lane] = s[k];
      }
    }
  }
}
#define TF_COLUMNS(N) template [[host_name("tf_delta_gdn_columns_" #N)]] kernel void tf_delta_gdn_columns<N>(device const vec<bfloat, 4>*, device const vec<bfloat, 4>*, device const bfloat*, device const float*, device const bfloat*, device const float4*, device const TfDeltaSegment*, constant TfDeltaParams&, device bfloat*, device const uint*, uint3, ushort);
TF_COLUMNS(1)
TF_COLUMNS(2)
TF_COLUMNS(4)

// tf_delta_gdn_pre for 128-wide heads, four taps and bf16 weights: a lane's channels load together, and no tails.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_delta_gdn_pre_vectors(device const vec<bfloat, 4>* projection [[buffer(0)]],
                                     device const bfloat* a [[buffer(1)]],
                                     device const bfloat* b [[buffer(2)]],
                                     device const vec<bfloat, 4>* history [[buffer(3)]],
                                     device const packed_ushort4* weights [[buffer(4)]],
                                     device const bfloat* decay_weight [[buffer(5)]],
                                     device const bfloat* time_bias [[buffer(6)]],
                                     device const packed_uint4* windows [[buffer(7)]],
                                     device const uint* row_slot [[buffer(8)]],
                                     constant TfDeltaParams& p [[buffer(9)]],
                                     device vec<bfloat, 4>* query [[buffer(10)]],
                                     device vec<bfloat, 4>* key [[buffer(11)]],
                                     device vec<bfloat, 4>* value [[buffer(12)]],
                                     device float* decay [[buffer(13)]],
                                     device bfloat* mixing [[buffer(14)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = group.z, head = group.y, keep = p.taps - 1;
  const uint channels = (2 * p.nk * p.dk + p.nv * p.dv) / 4, at = head * 32 + lane;
  const uint4 sources = uint4(windows[row]);
  float4 taps[4];
  _Pragma("clang loop unroll(full)")
  for (uint tap = 0; tap < 4; tap++) {
    const uint source = sources[tap];
    device const vec<bfloat, 4>* from = source < keep ? history + (row_slot[row] * keep + source) * channels : projection + (source - keep) * channels;
    taps[tap] = float4(from[at]);
  }
  float activated[4];
  _Pragma("clang loop unroll(full)")
  for (uint part = 0; part < 4; part++) {
    const float4 w = as_type<float4>(uint4(ushort4(weights[head * p.dk + lane * 4 + part])) << 16);
    float result = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint tap = 0; tap < 4; tap++) result += w[tap] * taps[tap][part];
    const float rounded = float(bfloat(result));
    const float sigmoid = float(bfloat(1.0f / (1.0f + metal::exp(-rounded))));
    activated[part] = float(bfloat(rounded * sigmoid));
  }
  if (head < 2 * p.nk) {
    float square = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint part = 0; part < 4; part++) square += activated[part] * activated[part];
    square = simd_sum(square);
    const float inverse = metal::rsqrt(square / float(p.dk) + 1e-6f);
    const float scale = head < p.nk ? float(bfloat(1.0f / float(p.dk))) : float(bfloat(metal::rsqrt(float(p.dk))));
    float4 out;
    _Pragma("clang loop unroll(full)")
    for (uint part = 0; part < 4; part++) out[part] = scale * float(bfloat(activated[part] * inverse));
    const uint position = (row * p.nk + head % p.nk) * 32 + lane;
    if (head < p.nk) query[position] = vec<bfloat, 4>(out);
    else key[position] = vec<bfloat, 4>(out);
    return;
  }
  const uint output_head = head - 2 * p.nk;
  value[(row * p.nv + output_head) * 32 + lane] = vec<bfloat, 4>(float4(activated[0], activated[1], activated[2], activated[3]));
  if (lane == 0) {
    const uint cell = row * p.nv + output_head, gate_at = p.zba_stride ? row * p.zba_stride + output_head : cell;
    const float shifted = float(bfloat(float(a[gate_at]) + float(time_bias[output_head])));
    const float softplus = float(bfloat(metal::max(shifted, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(shifted)))));
    decay[cell] = metal::exp(-metal::exp(float(decay_weight[output_head])) * softplus);
    mixing[cell] = bfloat(1.0f / (1.0f + metal::exp(-float(b[gate_at]))));
  }
}

// ---- one-row in-place step: prepare + chain scan fused into a single dispatch (dk = dv = 128) ----
// Each (head, 4-dim) group convs its own q/k/v channels with tf_delta_gdn_pre_step4's lane*4+sg
// coverage and reduction order, then runs tf_delta_gdn_chain's update on the committed state.
// The conv window shifts in tf_delta_gdn_post_step instead: writing history here would race
// sibling groups that still read their shared key head's window for their own conv.

inline float tf_delta_step_conv(device const bfloat* history, device const bfloat* projection,
    device const void* weights, device const uint* windows, uint row, uint slot, uint channel,
    constant TfDeltaParams& p, uint channels) {
  const uint keep = p.taps - 1;
  float result = 0.0f;
  for (uint tap = 0; tap < p.taps; ++tap) {
    const uint source = windows[row * p.taps + tap];
    const float input = source < keep ? float(history[(slot * keep + source) * channels + channel]) : float(projection[(source - keep) * channels + channel]);
    result += tf_delta_weight(weights, channel * p.taps + tap, p.weight_flags, 0) * input;
  }
  const float rounded = float(bfloat(result));
  const float sigmoid = float(bfloat(1.0f / (1.0f + metal::exp(-rounded))));
  return float(bfloat(rounded * sigmoid));
}

kernel void tf_delta_gdn_step(device const bfloat* projection [[buffer(0)]],
    device const bfloat* a [[buffer(1)]], device const bfloat* b [[buffer(2)]],
    device const bfloat* history [[buffer(3)]], device const void* weights [[buffer(4)]],
    device const void* decay_weight [[buffer(5)]], device const void* time_bias [[buffer(6)]],
    device const uint* windows [[buffer(7)]], device const uint* row_slot [[buffer(8)]],
    device const float* committed [[buffer(9)]], device const TfDeltaSegment* segments [[buffer(10)]],
    constant TfDeltaParams& p [[buffer(11)]], device bfloat* output [[buffer(12)]],
    device float* next_state [[buffer(13)]],
    uint3 position [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint segment_index = position.z / p.nv, head = position.z % p.nv;
  const uint dimension = position.y, key_head = head / (p.nv / p.nk);
  const uint channels = 2 * p.nk * p.dk + p.nv * p.dv;
  const TfDeltaSegment span = segments[segment_index];
  const uint q_ch = key_head * p.dk + lane * 4 + sg;
  const uint k_ch = (p.nk + key_head) * p.dk + lane * 4 + sg;
  const uint v_ch = 2 * p.nk * p.dk + head * p.dv + lane * 4 + sg;
  const uint state_stride = p.nv * p.dv * p.dk;
  const uint column = (head * p.dv + dimension) * p.dk + lane * 4;
  const float qscale = float(bfloat(1.0f / float(p.dk)));
  const float kscale = float(bfloat(metal::rsqrt(float(p.dk))));
  threadgroup float q_act[129], k_act[129], v_act[128];
  float state[4];
  for (uint part = 0; part < 4; ++part) state[part] = committed[span.state_slot * state_stride + column + part];
  for (uint node = 0; node < span.rows; ++node) {
    const uint row = span.first + node, slot = row_slot[row];
    q_act[sg * 32 + lane] = tf_delta_step_conv(history, projection, weights, windows, row, slot, q_ch, p, channels);
    k_act[sg * 32 + lane] = tf_delta_step_conv(history, projection, weights, windows, row, slot, k_ch, p, channels);
    v_act[sg * 32 + lane] = tf_delta_step_conv(history, projection, weights, windows, row, slot, v_ch, p, channels);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float square_q = 0.0f, square_k = 0.0f;
      for (uint part = 0; part < 4; ++part) {
        square_q += q_act[part * 32 + lane] * q_act[part * 32 + lane];
        square_k += k_act[part * 32 + lane] * k_act[part * 32 + lane];
      }
      square_q = simd_sum(square_q);
      square_k = simd_sum(square_k);
      if (lane == 0) {
        q_act[128] = metal::rsqrt(square_q / float(p.dk) + 1e-6f);
        k_act[128] = metal::rsqrt(square_k / float(p.dk) + 1e-6f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_q = q_act[128], inv_k = k_act[128];
    float q4[4], k4[4];
    for (uint part = 0; part < 4; ++part) {
      q4[part] = float(bfloat(qscale * float(bfloat(q_act[part * 32 + lane] * inv_q))));
      k4[part] = float(bfloat(kscale * float(bfloat(k_act[part * 32 + lane] * inv_k))));
    }
    const uint at = row * p.nv + head, gate_at = p.zba_stride ? row * p.zba_stride + head : at;
    const float incoming = float(bfloat(v_act[(dimension & 3) * 32 + (dimension >> 2)]));
    const float shifted = float(bfloat(float(a[gate_at]) + tf_delta_weight(time_bias, head, p.weight_flags, 2)));
    const float softplus = float(bfloat(metal::max(shifted, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(shifted)))));
    const float forget = metal::exp(-metal::exp(tf_delta_weight(decay_weight, head, p.weight_flags, 1)) * softplus);
    const float mix = float(bfloat(1.0f / (1.0f + metal::exp(-float(b[gate_at])))));
    float remembered = 0.0f;
    for (uint part = 0; part < 4; ++part) { state[part] = state[part] * forget; remembered += state[part] * k4[part]; }
    remembered = simd_sum(remembered);
    const float correction = (incoming - remembered) * mix;
    float result = 0.0f;
    for (uint part = 0; part < 4; ++part) { state[part] += k4[part] * correction; result += state[part] * q4[part]; }
    result = simd_sum(result);
    if (lane == 0) output[at * p.dv + dimension] = bfloat(result);
    threadgroup_barrier(mem_flags::mem_threadgroup); // a fast thread may not overwrite the act arrays early
  }
  for (uint part = 0; part < 4; ++part) next_state[span.next_slot * state_stride + column + part] = state[part];
}

// One conv channel's window shift: all inputs read before any write, as tf_delta_gdn_pre_step4
// does — correct for any window order, not just canonical increasing sources.
inline void tf_delta_step_window(device bfloat* history, device const bfloat* projection,
    device const uint* windows, uint row, uint slot, uint channel, constant TfDeltaParams& p, uint channels) {
  const uint keep = p.taps - 1;
  float inputs[8];
  for (uint tap = 0; tap < p.taps; ++tap) {
    const uint source = windows[row * p.taps + tap];
    inputs[tap] = source < keep ? float(history[(slot * keep + source) * channels + channel]) : float(projection[(source - keep) * channels + channel]);
  }
  for (uint tap = 0; tap < keep; ++tap) history[(slot * keep + tap) * channels + channel] = bfloat(inputs[tap + 1]);
}

// Fused-step gate: post body + optional group sums + the conv window shift pre_step4 used to do.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_delta_gdn_post_step(
    device const bfloat* recurrence [[buffer(0)]], device const bfloat* gate [[buffer(1)]],
    device const void* norm [[buffer(2)]], constant TfDeltaParams& p [[buffer(3)]],
    device bfloat* output [[buffer(4)]], device float* XS [[buffer(5)]], constant uint& stride [[buffer(6)]],
    device bfloat* history [[buffer(7)]], device const uint* windows [[buffer(8)]],
    device const uint* row_slot [[buffer(9)]], device const bfloat* projection [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  tf_delta_gdn_post_body<4>(recurrence, gate, norm, p, output, group, lane);
  threadgroup_barrier(mem_flags::mem_device);
  if (stride != 0 && (lane & 15) == 0) {
    const uint g = group.y * 2 + (lane >> 4);
    const device bfloat* row_out = output + size_t(group.z) * p.nv * 128;
    float acc = 0.0f;
    for (int i = 0; i < 64; i++) acc += float(row_out[g * 64 + i]);
    XS[g * stride + group.z] = acc;
  }
  const uint row = group.z, head = group.y, slot = row_slot[row], ratio = p.nv / p.nk;
  const uint channels = 2 * p.nk * p.dk + p.nv * p.dv;
  for (uint part = 0; part < 4; ++part)
    tf_delta_step_window(history, projection, windows, row, slot, 2 * p.nk * p.dk + head * p.dv + lane * 4 + part, p, channels);
  if (head % ratio == 0) {
    const uint key_head = head / ratio;
    for (uint part = 0; part < 4; ++part) {
      tf_delta_step_window(history, projection, windows, row, slot, key_head * p.dk + lane * 4 + part, p, channels);
      tf_delta_step_window(history, projection, windows, row, slot, (p.nk + key_head) * p.dk + lane * 4 + part, p, channels);
    }
  }
}

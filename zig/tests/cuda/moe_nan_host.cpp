// The production NaN-preserving clamps under a scalar host ABI.
#include <math.h>
#define __device__
#define __forceinline__ inline
#include "common/fclamp.cuh"

// glm_triton.cuh's ops for the host: libm's exp, one IEEE divide, and rounding to bf16's nearest even.
#include <stdint.h>
#include <string.h>
static float __fmul_rn(float a, float b) { return a * b; }
static float __shfl_xor_sync(unsigned, float v, int) { return v; }
namespace glm_triton {
static float div_full(float a, float b) { return a / b; }
static float exp_approx(float x) { return expf(x); }
static float rbf(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  u = v != v ? 0x7fc00000u : (u + (((u >> 16) & 1u) + 0x7fffu)) & 0xffff0000u;
  memcpy(&v, &u, 4);
  return v;
}
}  // namespace glm_triton
#include "glm_host/glm_swiglu.cuh"

extern "C" float glm_swiglu_host(float g, float u, float limit) { return glm_moe::swiglu1<false>(g, u, limit); }
extern "C" float ling_swiglu_host(float g, float u, float limit) { return glm_moe::swiglu1<true>(g, u, limit); }

// GLM's SwiGLU with the clamps it had, the finite-input control.
extern "C" float old_glm_swiglu(float g, float u, float limit) {
  g = fminf(g, limit);
  u = fminf(fmaxf(u, 0.0f - limit), limit);
  const float s = glm_triton::rbf(glm_triton::div_full(g, glm_triton::exp_approx(0.0f - g) + 1.0f));
  return glm_triton::rbf(__fmul_rn(u, s));
}

extern "C" float tf_clamp_hi_host(float v, float hi) { return tf_clamp_hi(v, hi); }
extern "C" float tf_clamp_lo_hi_host(float v, float lo, float hi) { return tf_clamp_lo_hi(v, lo, hi); }

// The fminf/fmaxf forms the clamps replace, kept as the finite-input control.
extern "C" float old_clamp_hi(float v, float hi) { return fminf(v, hi); }
extern "C" float old_clamp_lo_hi(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }

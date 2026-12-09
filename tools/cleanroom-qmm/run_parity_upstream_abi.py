#!/usr/bin/env python3
"""TF-04 upstream-ABI parity: run one clean-room QMM/Q4 variant on llvmpipe,
compare against a float64 reference of the spec formula
    out[m,n] = sum_k x[m,k] * (float(q[n,k]) * scale[n,k/64] + bias[n,k/64])
with f32 accumulation and a single RNE bf16 store.

Usage: run_parity.py <variant.spv> <case> [seed]
Cases: m2n8k128 | offsets | nonfinite | rows4 | rows5 | big
Gates printed: PARITY, GUARDS, NONFINITE, plus reference summary.
"""
import math
import struct
import sys

import numpy as np
import vulkan as vk

GUARD = 16  # guard words (fixture `tail`)


def vk_check(x):
    if x != vk.VK_SUCCESS:
        raise RuntimeError(f"vulkan error {x}")


def bf16_bits_from_u32(u32):
    """Spec RNE: lsb = (u>>16)&1; bias = 0x7fff+lsb; (u+bias)>>16; NaN -> (u>>16)|0x40."""
    if (u32 & 0x7fffffff) > 0x7f800000:  # NaN
        return (u32 >> 16) | 0x40
    lsb = (u32 >> 16) & 1
    return (u32 + 0x7fff + lsb) >> 16


def to_bf16(f64):
    f32v = np.float32(f64)
    u32 = struct.unpack("<I", struct.pack("<f", f32v))[0]
    return bf16_bits_from_u32(u32)


def from_bf16(bits):
    return struct.unpack("<f", struct.pack("<I", int(bits) << 16))[0]


def local_size_from_spv(path):
    code = np.fromfile(path, dtype=np.uint32)
    # OpExecutionMode (opcode 16, 6 words): [wc|16, entry, LocalSize(17), lx, ly, lz]
    for i in range(len(code) - 5):
        if (int(code[i]) & 0xFFFF) == 16 and (int(code[i]) >> 16) == 6 and int(code[i + 2]) == 17:
            return int(code[i + 3])
    raise RuntimeError("no GLCompute LocalSize literal found")


class Case:
    def __init__(self, name, M, N, K, act_f32, offsets=None, at=None):
        self.name, self.M, self.N, self.K = name, M, N, K
        self.act_f32 = act_f32
        self.at = dict(x=0, w=0, scales=0, biases=0, out=0)
        self.at.update(offsets or {})
        self.at_bytes = {k: v * (4 if k == "w" else 2) for k, v in self.at.items()}
        self.tile = at is None or at in ("tile", "tile_rows")
        self.mode = at or "rows"

    def padded_n(self):
        return self.N if self.mode == "rows" else ((self.N + 31) // 32) * 32


def build_inputs(case, seed):
    rng = np.random.default_rng(seed)
    M, N, K = case.M, case.N, case.K
    groups = K // 64
    # x: bf16 bits [M,K]
    xf = (rng.standard_normal((M, K)) * 0.5).astype(np.float32)
    x_bits = (xf.view(np.uint32) & np.uint32(0xFFFF0000)) >> 16
    xb = x_bits.astype(np.uint16).ravel()
    # w: row-major [N, K/8] u32 words, random nibbles
    w = rng.integers(0, 0x100000000, size=(N, K // 8), dtype=np.uint64).astype(np.uint32)
    # scales/biases bf16 bits [N, groups]; biases small, scales small positive
    sb = (rng.random((N, groups)) * 0.03 + 0.01).astype(np.float32)
    bb = ((rng.random((N, groups)) - 0.5) * 0.02).astype(np.float32)
    s_bits = ((sb.view(np.uint32) & np.uint32(0xFFFF0000)) >> 16).astype(np.uint16)
    b_bits = ((bb.view(np.uint32) & np.uint32(0xFFFF0000)) >> 16).astype(np.uint16)
    return dict(xf=xf, x=xb, w=w, s=s_bits, b=b_bits)


def tile_repack_words(case, arr):
    """Row-major [N, K/8] u32 words -> tiled uvec4 vectors:
    dst word index ((tile*vectors + j)*32 + lane)*4 + c (tile.zig vector copies)."""
    K, N = case.K, case.N
    vectors = K // 32
    padded = case.padded_n()
    dst = np.zeros(((padded // 32) * vectors * 32 * 4,), np.uint32)
    for c in range(N):
        for j in range(vectors):
            at = (((c // 32) * vectors + j) * 32 + (c % 32)) * 4
            dst[at:at + 4] = arr[c, j * 4:(j + 1) * 4]
    return dst


def tile_repack(case, arr, elems_per_col_group):
    """Row-major [N, groups_of_elems] -> tiled [tiles, elems_per_group, 32 lanes]."""
    M, N, K = case.M, case.N, case.K
    padded = case.padded_n()
    per = elems_per_col_group
    src = arr.reshape(N, per)
    dst = np.zeros((padded // 32, per, 32), dtype=arr.dtype)
    for c in range(N):
        dst[c // 32, :, c % 32] = src[c]
    return dst.ravel()


def inputs_for_variant(case, inp, variant):
    """Return buffers (x, w, s, b) as flat arrays with guards, per variant layout."""
    if variant in ("qmm_q4_tile", "qmm_q4_tile_f32", "qmm_q4_tile_rows"):
        w = tile_repack_words(case, inp["w"])                  # u32 words, 16-byte vectors per lane
        s = tile_repack(case, inp["s"], case.K // 64)
        b = tile_repack(case, inp["b"], case.K // 64)
    else:
        w = inp["w"].ravel()
        s = inp["s"].ravel()
        b = inp["b"].ravel()
    x = inp["x"] if not case.act_f32 else None
    return x, w, s, b


def guard_buf(data, word_bytes, lead=0, dtype=None):
    """[lead][data][GUARD poison words]; poison 0xffff (u16) / 0xffffffff (u32)."""
    if dtype is None:
        dtype = np.uint32 if word_bytes == 4 else np.uint16
    poison = 0xFFFFFFFF if dtype == np.uint32 else 0xFFFF
    lead_words = lead
    out = np.concatenate([
        np.full(lead_words, poison, dtype=dtype),
        np.asarray(data, dtype=dtype).ravel(),
        np.full(GUARD, poison, dtype=dtype),
    ])
    return out


def reference64(case, inp, variant, x_bits_override=None):
    """f64 reference of the spec formula (per-element dequantized weight, no factoring)."""
    M, N, K = case.M, case.N, case.K
    groups = K // 64
    if case.act_f32:
        xf = inp["xf"].astype(np.float32)
    else:
        xf = (np.asarray(inp["x"], np.uint32).reshape(M, K) << 16).view(np.float32)
    if x_bits_override is not None:
        x = np.frombuffer(struct.pack(f"<{M*K}H", *x_bits_override), dtype=np.uint16)
        xf = (x.astype(np.uint32) << 16).view(np.float32).reshape(M, K)
    want = np.zeros((M, N))
    codes = inp["w"]
    s_bits = inp["s"].ravel()
    b_bits = inp["b"].ravel()
    for m in range(M):
        for n in range(N):
            acc = 0.0
            for k in range(K):
                word = int(codes[n, k // 8])
                q = (word >> (4 * (k % 8))) & 0xF
                g = n * groups + k // 64
                s = from_bf16(int(s_bits[g]))
                b = from_bf16(int(b_bits[g]))
                acc += float(xf[m, k]) * (q * s + b)
            want[m, n] = acc
    return want


def push_params(case):
    M, N, K = case.M, case.N, case.K
    pn = case.padded_n()
    at = case.at
    f = [0] * 30
    f[0] = M * N                 # count
    f[1] = 4                     # operation (4-bit affine)
    f[2] = M * K                 # lhs_size
    f[3] = pn * K // 8           # rhs_size (u32 words)
    f[4] = 64                    # reduce_size (group size)
    f[5] = M * N                 # output_size
    f[6] = at["x"]               # lhs_offset (x elements)
    f[7] = at["w"]               # rhs_offset (u32 words)
    f[8] = at["out"]             # output_offset (out elements)
    f[9] = pn * K // 64          # aux_size
    f[10] = at["scales"]         # aux_offset (u16 elements; biases share it)
    f[11], f[12], f[13] = M, N, K
    f[14] = 0                    # flags
    f[15] = struct.unpack("<I", struct.pack("<f", 1.0))[0]
    f[16] = struct.unpack("<I", struct.pack("<f", 0.0))[0]
    f[17] = 2                    # dims
    f[18] = 1                    # shape[0] = single batch
    return struct.pack("<30I", *f)


def dispatch_groups(case, variant, local):
    M, N, K = case.M, case.N, case.K
    if variant == "qmm_q4_vec4":
        threads = M * N * 32
    elif variant == "qmm_q4_tile_rows":
        threads = ((M + 3) // 4) * (((N + 31) // 32) * 16)
    else:
        threads = M * N
    return (threads + local - 1) // local


# ---------------- Vulkan plumbing ----------------

def gpu_run(spv, case, variant, bufs, seed):
    inst = vk.vkCreateInstance(
        vk.VkInstanceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO), None)
    phys = vk.vkEnumeratePhysicalDevices(inst)[0]
    fams = vk.vkGetPhysicalDeviceQueueFamilyProperties(phys)
    qfam = next(i for i, f in enumerate(fams) if f.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)
    from vulkan._vulkan import ffi as _ffi
    feat16 = vk.VkPhysicalDevice16BitStorageFeatures(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        storageBuffer16BitAccess=True)
    dev = vk.vkCreateDevice(phys, vk.VkDeviceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        queueCreateInfoCount=1,
        pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=qfam, queueCount=1, pQueuePriorities=[1.0])],
        pNext=_ffi.addressof(feat16)), None)
    queue = vk.vkGetDeviceQueue(dev, qfam, 0)

    def host_type(bits):
        props = vk.vkGetPhysicalDeviceMemoryProperties(phys)
        for i, mt in enumerate(props.memoryTypes):
            if bits & (1 << i) and (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) \
                    and (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):
                return i
        raise RuntimeError("no host-visible memory type")

    def make_buf(size):
        buf = vk.vkCreateBuffer(dev, vk.VkBufferCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, size=size,
            usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        req = vk.vkGetBufferMemoryRequirements(dev, buf)
        mem = vk.vkAllocateMemory(dev, vk.VkMemoryAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=req.size,
            memoryTypeIndex=host_type(req.memoryTypeBits)), None)
        vk.vkBindBufferMemory(dev, buf, mem, 0)
        return buf, mem, req.size

    names = ("x", "w", "s", "b", "y")
    buffers = {n: make_buf(bufs[n].nbytes) for n in names}
    for n in names:
        buf, mem, size = buffers[n]
        ptr = vk.vkMapMemory(dev, mem, 0, size, 0)
        ptr[0:bufs[n].nbytes] = bufs[n].tobytes()
        vk.vkUnmapMemory(dev, mem)

    from vulkan._vulkan import ffi
    with open(spv, "rb") as fh:
        code = fh.read()
    mod = vk.vkCreateShaderModule(dev, vk.VkShaderModuleCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        codeSize=len(code), pCode=code), None)
    bindings = [vk.VkDescriptorSetLayoutBinding(
        binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(5)]
    dsl = vk.vkCreateDescriptorSetLayout(dev, vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        bindingCount=5, pBindings=bindings), None)
    pl = vk.vkCreatePipelineLayout(dev, vk.VkPipelineLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        setLayoutCount=1, pSetLayouts=[dsl],
        pushConstantRangeCount=1,
        pPushConstantRanges=[vk.VkPushConstantRange(
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=120)]), None)
    name_buf = ffi.new('char[]', b'main')
    ci = vk.VkComputePipelineCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        stage=vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=name_buf),
        layout=pl)
    pipe = vk.vkCreateComputePipelines(dev, None, 1,
                                       ffi.new('VkComputePipelineCreateInfo[]', [ci]), None)[0]
    pool = vk.vkCreateDescriptorPool(dev, vk.VkDescriptorPoolCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        maxSets=1, poolSizeCount=1,
        pPoolSizes=[vk.VkDescriptorPoolSize(
            type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=5)]), None)
    dset = vk.vkAllocateDescriptorSets(dev, vk.VkDescriptorSetAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        descriptorPool=pool, descriptorSetCount=1, pSetLayouts=[dsl]))[0]
    infos = [vk.VkDescriptorBufferInfo(buffer=buffers[n][0], offset=0,
                                       range=buffers[n][2]) for n in names]
    writes = [vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=dset,
        dstBinding=i, descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pBufferInfo=[inf])
        for i, inf in enumerate(infos)]
    vk.vkUpdateDescriptorSets(dev, 5, ffi.new('VkWriteDescriptorSet[]', writes), 0, None)
    cpool = vk.vkCreateCommandPool(dev, vk.VkCommandPoolCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, queueFamilyIndex=qfam), None)
    cmd = vk.vkAllocateCommandBuffers(dev, vk.VkCommandBufferAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        commandPool=cpool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount=1))[0]
    push = push_params(case)
    local = local_size_from_spv(spv)
    groups = dispatch_groups(case, variant, local)
    vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO))
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                               ffi.new('VkDescriptorSet[]', [dset]), 0, None)
    push_buf = ffi.new('char[]', push)
    vk.vkCmdPushConstants(cmd, pl, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(push), push_buf)
    vk.vkCmdDispatch(cmd, groups, 1, 1)
    vk.vkEndCommandBuffer(cmd)
    vk.vkQueueSubmit(queue, 1, ffi.new('VkSubmitInfo[]', [vk.VkSubmitInfo(
        sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1,
        pCommandBuffers=ffi.new('VkCommandBuffer[]', [cmd]))]), None)
    vk.vkQueueWaitIdle(queue)

    def readback(n):
        buf, mem, size = buffers[n]
        ptr = vk.vkMapMemory(dev, mem, 0, size, 0)
        data = bytes(ptr[0:size])
        vk.vkUnmapMemory(dev, mem)
        return np.frombuffer(data, dtype=bufs[n].dtype).copy()

    out = {n: readback(n) for n in names}
    for n in names:
        vk.vkDestroyBuffer(dev, buffers[n][0], None)
        vk.vkFreeMemory(dev, buffers[n][1], None)
    vk.vkDestroyDevice(dev, None)
    vk.vkDestroyInstance(inst, None)
    return out, local, groups


# ---------------- gates ----------------

def bf16_ulp(ref):
    a = abs(ref)
    if a == 0:
        return 2.0 ** -133
    return 2.0 ** (math.floor(math.log2(a)) - 7)


def run_case(spv, variant, case, seed):
    inp = build_inputs(case, seed)
    if case.name == "nonfinite":
        # x[0,0] = +inf; column 0: scales 0, biases +0.5 -> w = bias != 0 -> x*w = +inf
        xf = inp["xf"].copy()
        xf[0, 0] = np.inf
        inp["xf"] = xf
        inp["x"] = ((xf.view(np.uint32) & np.uint32(0xFFFF0000)) >> 16).astype(np.uint16).ravel()
        pn = case.padded_n()
        inp["s"][:, 0] = np.uint16(to_bf16(0.0))
        inp["b"][:, 0] = np.uint16(to_bf16(0.5))
        if case.mode in ("tile", "tile_rows"):
            # rebuild tiled s/b with the column edits
            pass
    x, w, s, b = inputs_for_variant(case, inp, variant)
    at = case.at
    if case.act_f32:
        # f32 activations: x buffer is f32 (M*K words) with u32 guards
        x_words = inp["xf"].astype(np.float32).view(np.uint32).ravel()
        xbuf = np.concatenate([np.full(at["x"], 0xFFFFFFFF, np.uint32), x_words,
                               np.full(GUARD, 0xFFFFFFFF, np.uint32)])
    else:
        xbuf = guard_buf(x, 2, lead=at["x"])
    wbuf = guard_buf(w, 4, lead=at["w"] // 1)  # w offsets in u32 words
    sbuf = guard_buf(s, 2, lead=at["scales"])
    bbuf = guard_buf(b, 2, lead=at["biases"])
    # out: f32 words under ACT_F32, bf16 u16 otherwise; leading region = output_offset poison
    if case.act_f32:
        ybuf = np.concatenate([np.full(at["out"], 0xFFFFFFFF, np.uint32),
                               np.zeros(case.M * case.N, np.uint32),
                               np.full(GUARD, 0xFFFFFFFF, np.uint32)])
        dtype = np.uint32
    else:
        ybuf = np.concatenate([np.full(at["out"], 0xFFFF, np.uint16),
                               np.zeros(case.M * case.N, np.uint16),
                               np.full(GUARD, 0xFFFF, np.uint16)])
        dtype = np.uint16
    bufs = {"x": xbuf, "w": wbuf, "s": sbuf, "b": bbuf, "y": ybuf}
    read, local, groups = gpu_run(spv, case, variant, bufs, seed)
    print(f"  local_size={local} groups={groups}")
    ok = True
    # guards
    for n, ab in (("x", GUARD if not case.act_f32 else GUARD), ("w", GUARD), ("s", GUARD), ("b", GUARD)):
        poison = 0xFFFFFFFF if bufs[n].dtype == np.uint32 else 0xFFFF
        tail = read[n][-ab:]
        if not np.all(tail == poison):
            print(f"  guard clobbered in {n}: {tail[:4]}")
            ok = False
    ytail = read["y"][-GUARD:]
    if not np.all(ytail == (0xFFFFFFFF if dtype == np.uint32 else 0xFFFF)):
        print(f"  guard clobbered in y tail: {ytail}")
        ok = False
    print(f"GATE GUARDS: {'PASS' if ok else 'FAIL'}")
    guards_ok = ok

    if case.name == "nonfinite":
        # find outputs: every column-0 output must be the +-inf class, not NaN
        ok = True
        for m in (0,):  # only row 0 carries x[0,0] = +inf
            i = m * case.N + 0
            bits = int(read["y"][at["out"] + i])
            if case.act_f32:
                is_inf = (bits & 0x7FFFFFFF) == 0x7F800000
            else:
                is_inf = (bits & 0x7FFF) == 0x7F80
            if not is_inf:
                print(f"  out[0,{i}] bits={bits:#06x} expected inf class")
                ok = False
        print(f"GATE NONFINITE (x=+inf, q=0, bias!=0 -> +-inf class, not NaN): {'PASS' if ok else 'FAIL'}")
        return guards_ok and ok, read

    want = reference64(case, inp, variant)
    # compare: bf16(gpu) vs f64 ref within 2 bf16 ulp (f32 accum + rounding slack)
    ok = True
    worst = 0.0
    for i in range(case.M * case.N):
        bits = int(read["y"][at["out"] + i])
        if case.act_f32:
            got = struct.unpack("<f", struct.pack("<I", bits))[0]
        else:
            got = from_bf16(bits)
        ref = want.ravel()[i]
        tol = 2 * bf16_ulp(ref) + 1e-30
        err = abs(got - ref)
        ratio = err / tol
        worst = max(worst, ratio)
        if err > tol:
            m, n = divmod(i, case.N)
            print(f"  MISMATCH [{m},{n}]: got {got!r} ({bits:#06x}) ref {ref!r} err {err:.3e} tol {tol:.3e}")
            ok = False
    print(f"  worst err/tol = {worst:.3f} over {case.M * case.N} outputs")
    print(f"GATE PARITY ({case.name}, {variant}): {'PASS' if ok else 'FAIL'}")
    return guards_ok and ok, read


def main():
    spv, variant, case_name = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    act = variant in ("qmm_f32", "qmm_q4_tile_f32")
    if variant in ("qmm_q4_tile", "qmm_q4_tile_f32"):
        mode = "tile"
    elif variant == "qmm_q4_tile_rows":
        mode = "tile_rows"
    else:
        mode = "rows"
    cases = {
        "m2n8k128": Case("m2n8k128", 2, 8, 128, act, at=mode),
        "offsets": Case("offsets", 2, 8, 128, act,
                        offsets=dict(x=128, w=64, scales=256, biases=256, out=512),
                        at=mode),
        "nonfinite": Case("nonfinite", 2, 8, 128, act, at=mode),
        "rows4": Case("rows4", 4, 8, 128, act, at="tile_rows"),
        "rows5": Case("rows5", 5, 8, 128, act, at="tile_rows"),
        "big": Case("big", 6, 40, 256, act, at=mode),
    }
    case = cases[case_name]
    print(f"=== {variant} case={case.name} M={case.M} N={case.N} K={case.K} act_f32={act}")
    ok, _ = run_case(spv, variant, case, seed)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

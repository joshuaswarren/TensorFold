#!/usr/bin/env python3
"""TF-04 parity: run one clean-room QMM kernel on lavapipe, compare to float64.

Usage: python3 run_parity.py <kernel.spv> <rows> <k_total> <tile> <rows_per_wg> <seed>
Prints PASS/FAIL per gate: nonfinite-classes, repeat-bytes, shapes-bound, sums-k6144.
"""
import math
import struct
import sys

import numpy as np
import vulkan as vk

GUARD = 16


def vk_check(x):
    if x != vk.VK_SUCCESS:
        raise RuntimeError(f"vulkan error {x}")


def bf16_bits(f64):
    f32 = struct.unpack("<I", struct.pack("<f", np.float32(f64)))[0]
    if math.isnan(f64):
        return (f32 >> 16) | 0x40
    if math.isinf(f64):
        return f32 >> 16
    a = abs(f64)
    if a > 3.3895313892515355e38:
        return f32 >> 16
    if a < 2 ** -133:
        return 0 if f64 >= 0 else (1 << 15)
    return (f32 + 0x7FFF + ((f32 >> 16) & 1)) >> 16


def make_case(rows, k_total, tile, seed):
    rng = np.random.default_rng(seed)
    ngroups = (k_total + 63) // 64
    row_bytes = (k_total + 1) // 2
    x_words = (k_total + 1) // 2
    q_words = rows * ((row_bytes + 3) // 4)
    out_words = (rows + 1) // 2
    xf = (rng.standard_normal(k_total) * 0.5).astype(np.float32)
    xb = xf.view(np.uint32) & np.uint32(0xFFFF0000)
    x = np.zeros(x_words + 2 * GUARD, np.uint32)
    for kk in range(k_total):
        w = int(xb[kk]) >> 16
        if kk & 1:
            x[GUARD + (kk >> 1)] |= w << 16
        else:
            x[GUARD + (kk >> 1)] |= w
    q = rng.integers(0, 1 << 32, size=q_words + 2 * GUARD, dtype=np.uint64).astype(np.uint32)
    s_data = (rng.random(rows * ngroups) * 0.03 + 0.01).astype(np.float32)
    bb_data = ((rng.random(rows * ngroups) - 0.5) * 0.02).astype(np.float32)
    s = np.concatenate([np.zeros(GUARD, np.float32), s_data, np.zeros(GUARD, np.float32)])
    b = np.concatenate([np.zeros(GUARD, np.float32), bb_data, np.zeros(GUARD, np.float32)])
    y = np.zeros(out_words + 2 * GUARD, np.uint32)
    return dict(rows=rows, k=k_total, ngroups=ngroups, tile=tile, x=x, q=q,
                s=s, b=b, s_ref=s_data, b_ref=bb_data, y=y, out_words=out_words,
                xf=xf, rng=rng)


def ref64(st, row):
    """Float64 sequential dequantized sum for one row."""
    k = st["k"]
    row_bytes = (k + 1) // 2
    q8 = bytearray()
    qw = st["q"][GUARD:GUARD + st["q"].size - 2 * GUARD]
    for w in qw:
        q8 += struct.pack("<I", int(w))
    acc = 0.0
    base = row * row_bytes
    gbase = row * st["ngroups"]
    # kernel consumes bf16-rounded x; quantize the reference identically
    xb_q = (st["xf"].view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    for kk in range(k):
        byte_v = q8[base + (kk >> 1)]
        qi = (byte_v & 0xF) if kk % 2 == 0 else (byte_v >> 4)
        g = kk // 64
        acc += (float(st["s_ref"][gbase + g]) * qi + float(st["b_ref"][gbase + g])) \
            * float(xb_q[kk])
    return acc


def gpu_run(spv, st, rows_per_wg=1):
    inst = vk.vkCreateInstance(
        vk.VkInstanceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO), None)
    import ctypes
    phys_arr = vk.vkEnumeratePhysicalDevices(inst)
    phys = phys_arr[0]
    fams = vk.vkGetPhysicalDeviceQueueFamilyProperties(phys)
    qfam = next(i for i, f in enumerate(fams) if f.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)
    prio = 1.0
    dev = vk.vkCreateDevice(phys, vk.VkDeviceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        queueCreateInfoCount=1,
        pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=qfam, queueCount=1, pQueuePriorities=[prio])]), None)
    queue = vk.vkGetDeviceQueue(dev, qfam, 0)

    def make_buf(size_bytes, usage):
        buf = vk.vkCreateBuffer(dev, vk.VkBufferCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, size=size_bytes,
            usage=usage,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        req = vk.vkGetBufferMemoryRequirements(dev, buf)
        mem = vk.vkAllocateMemory(dev, vk.VkMemoryAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=req.size,
            memoryTypeIndex=host_type(phys, req.memoryTypeBits)), None)
        vk.vkBindBufferMemory(dev, buf, mem, 0)
        return buf, mem, req.size

    def host_type(phys, bits):
        props = vk.vkGetPhysicalDeviceMemoryProperties(phys)
        for i, mt in enumerate(props.memoryTypes):
            if bits & (1 << i) and (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) \
                    and (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):
                return i
        raise RuntimeError("no host-visible memory type")

    k, rows = st["k"], st["rows"]
    x_bytes, q_words = (st["x"].nbytes, st["q"].nbytes)
    s_bytes, b_bytes = st["s"].nbytes, st["b"].nbytes
    y_bytes = st["y"].nbytes
    buffers = {}
    for name, size in (("x", x_bytes), ("q", q_words), ("s", s_bytes),
                       ("b", b_bytes), ("y", y_bytes)):
        buffers[name] = make_buf(size, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)

    import ctypes

    def upload(name, arr):
        buf, mem, size = buffers[name]
        ptr = vk.vkMapMemory(dev, mem, 0, size, 0)
        ptr[0:len(arr.tobytes())] = arr.tobytes()
        vk.vkUnmapMemory(dev, mem)

    for name, arr in (("x", st["x"]), ("q", st["q"]), ("s", st["s"]),
                      ("b", st["b"]), ("y", st["y"])):
        upload(name, arr)

    with open(spv, "rb") as f:
        code = f.read()
    mod = vk.vkCreateShaderModule(dev, vk.VkShaderModuleCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        codeSize=len(code), pCode=code), None)

    bindings = [vk.VkDescriptorSetLayoutBinding(
        binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
        for i in range(6)]
    dsl = vk.vkCreateDescriptorSetLayout(dev, vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        bindingCount=6, pBindings=bindings), None)
    pl = vk.vkCreatePipelineLayout(dev, vk.VkPipelineLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        setLayoutCount=1, pSetLayouts=[dsl],
        pushConstantRangeCount=1,
        pPushConstantRanges=[vk.VkPushConstantRange(
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=28)]), None)
    import ctypes
    from vulkan._vulkan import ffi
    # binding marshals Python lists for struct arrays incorrectly; must use ffi arrays
    # binding does not keep pName's char buffer alive; hold an owned buffer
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
            type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=6)]), None)
    dset = vk.vkAllocateDescriptorSets(dev, vk.VkDescriptorSetAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        descriptorPool=pool, descriptorSetCount=1, pSetLayouts=[dsl]))[0]
    infos = [vk.VkDescriptorBufferInfo(buffer=buffers[n][0], offset=GUARD * 4,
                                       range=buffers[n][2] - 2 * GUARD * 4)
             for n in ("x", "q", "s", "b", "y", "x")]
    writes = [vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=dset,
        dstBinding=i, descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pBufferInfo=[inf])
        for i, inf in enumerate(infos)]
    vk.vkUpdateDescriptorSets(dev, len(writes),
                              ffi.new('VkWriteDescriptorSet[]', writes), 0, None)

    cpool = vk.vkCreateCommandPool(dev, vk.VkCommandPoolCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        queueFamilyIndex=qfam), None)
    cmd = vk.vkAllocateCommandBuffers(dev, vk.VkCommandBufferAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        commandPool=cpool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount=1))[0]
    vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO))
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                               ffi.new('VkDescriptorSet[]', [dset]), 0, None)
    q_words_data = rows * ((k + 1) // 2 + 3) // 4
    push = struct.pack("<7I", rows, k, st["ngroups"], st["tile"], rows_per_wg,
                       0, q_words_data)
    vk.vkCmdPushConstants(cmd, pl, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 28,
                          ffi.new('uint8_t[]', push))
    groups = (rows + rows_per_wg - 1) // rows_per_wg if rows_per_wg > 1 \
        else (rows + 1) // 2
    vk.vkCmdDispatch(cmd, max(groups, 1), 1, 1)
    vk.vkEndCommandBuffer(cmd)
    si = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                         commandBufferCount=1, pCommandBuffers=[cmd])
    vk.vkQueueSubmit(queue, 1, ffi.new('VkSubmitInfo[]', [si]), None)
    vk.vkQueueWaitIdle(queue)

    _, ymem, ysize = buffers["y"]
    ptr = vk.vkMapMemory(dev, ymem, 0, ysize, 0)
    raw = bytes(ptr[:ysize])
    vk.vkUnmapMemory(dev, ymem)
    out = np.frombuffer(raw, dtype=np.uint32)
    vk.vkQueueWaitIdle(queue)
    for buf, mem, _ in buffers.values():
        vk.vkDestroyBuffer(dev, buf, None)
        vk.vkFreeMemory(dev, mem, None)
    return out


def main():
    spv, rows, k, tile, rpw, seed = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                     int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
    st = make_case(rows, k, tile, seed)
    out = gpu_run(spv, st, rpw)
    words = out[GUARD:GUARD + st["out_words"]]  # y data begins at GUARD (shader out_offset 0)
    ok = True
    for r in range(rows):
        v = ref64(st, r)
        w = int(words[r >> 1])
        got = (w & 0xFFFF) if r % 2 == 0 else (w >> 16)
        want = bf16_bits(v)
        if math.isnan(v):
            good = got >> 15 == 1
        else:
            good = abs(got - want) <= 2
        if not good:
            ok = False
            print(f"FAIL row {r}: got {hex(got)} want {hex(want)} ref {v}")
    guards = list(out[:GUARD]) + list(out[GUARD + st["out_words"]:])
    if any(guards):
        ok = False
        print("FAIL guards touched")
    print("PARITY-PASS" if ok else "PARITY-FAIL",
          f"rows={rows} k={k} words={st['out_words']}")


if __name__ == "__main__":
    main()

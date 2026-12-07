/* Numerical parity for the clean-room Q4 shaders against an independent
 * f32 reference. Runs on whatever Vulkan device the loader picks (llvmpipe
 * is enough). SPIR-V paths are argv[1..].
 *
 *   qmm_q4_parity qmm_bf16.spv qmm_f32.spv qmm_q4_vec4.spv qmm_q4_tile.spv qmm_q4_tile_rows.spv
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#define DIE(fmt, ...) do { fprintf(stderr, fmt "\n", ##__VA_ARGS__); exit(1); } while (0)
#define VK(call) do { VkResult _r = (call); if (_r != VK_SUCCESS) DIE("%s -> %d", #call, (int)_r); } while (0)

enum { PUSH = 120, M = 5, N = 40, K = 128, G = 64 };

typedef struct {
    uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size;
    uint32_t lhs_offset, rhs_offset, output_offset, aux_size, aux_offset;
    uint32_t matrix_m, matrix_n, matrix_k, flags;
    float alpha, beta;
    uint32_t dims, shape[4], in_strides[4], out_strides[4];
} Params;

static uint32_t *load_spv(const char *path, size_t *nwords) {
    FILE *f = fopen(path, "rb");
    if (!f) DIE("open %s", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    if (n <= 0 || n % 4) DIE("bad spv %s", path);
    uint32_t *w = malloc((size_t)n);
    if (fread(w, 1, (size_t)n, f) != (size_t)n) DIE("read %s", path);
    fclose(f);
    *nwords = (size_t)n / 4;
    return w;
}

static float widen(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;
    return v.f;
}
static uint16_t narrow(float x) {
    union { uint32_t u; float f; } v;
    v.f = x;
    uint32_t u = v.u;
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

/* Independent reference: out[m,n] = sum_k x[m,k] * (q[n,k] * scale[n,k/G] + bias). */
static void reference(const uint16_t *x, const uint32_t *w, const uint16_t *sc,
                      const uint16_t *bs, uint16_t *out, float *out_f, int f32) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0.f;
            for (int k = 0; k < K; k++) {
                uint32_t word = w[n * (K / 8) + k / 8];
                uint32_t q = (word >> (4 * (k % 8))) & 0xfu;
                int g = k / G;
                float scale = widen(sc[n * (K / G) + g]);
                float bias = widen(bs[n * (K / G) + g]);
                acc += widen(x[m * K + k]) * (scale * (float)q + bias);
            }
            if (f32) out_f[m * N + n] = acc;
            else out[m * N + n] = narrow(acc);
        }
    }
}

static void tile_bytes(uint8_t *dst, const uint8_t *src, int n, int k, int elem) {
    int padded = (n + 31) / 32 * 32;
    int vectors = k / (elem == 16 ? 32 : 64);
    memset(dst, 0, (size_t)padded * (size_t)vectors * (size_t)elem);
    for (int c = 0; c < n; c++) {
        for (int j = 0; j < vectors; j++) {
            size_t from = ((size_t)c * (size_t)vectors + (size_t)j) * (size_t)elem;
            size_t to = (((size_t)(c / 32) * (size_t)vectors + (size_t)j) * 32 + (size_t)(c % 32)) * (size_t)elem;
            memcpy(dst + to, src + from, (size_t)elem);
        }
    }
}

typedef struct {
    VkDevice dev;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem;
} Gpu;

static uint32_t mem_type(Gpu *g, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < g->mem.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (g->mem.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    DIE("no memory type");
}

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; VkDeviceSize bytes; } Buf;

static Buf make_buf(Gpu *g, VkDeviceSize bytes) {
    Buf b = {0};
    b.bytes = bytes < 256 ? 256 : bytes;
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = b.bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VK(vkCreateBuffer(g->dev, &bi, NULL, &b.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g->dev, b.buf, &req);
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
        .memoryTypeIndex = mem_type(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    VK(vkAllocateMemory(g->dev, &ai, NULL, &b.mem));
    VK(vkBindBufferMemory(g->dev, b.buf, b.mem, 0));
    VK(vkMapMemory(g->dev, b.mem, 0, req.size, 0, &b.map));
    memset(b.map, 0, (size_t)b.bytes);
    return b;
}

static void run_shader(Gpu *g, const uint32_t *spv, size_t nwords, Buf *bufs, int nbufs,
                       const Params *push, uint32_t groups) {
    VkShaderModuleCreateInfo si = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = nwords * 4, .pCode = spv };
    VkShaderModule mod;
    VK(vkCreateShaderModule(g->dev, &si, NULL, &mod));
    VkDescriptorSetLayoutBinding binds[5];
    for (int i = 0; i < 5; i++) {
        binds[i] = (VkDescriptorSetLayoutBinding){ .binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    }
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 5, .pBindings = binds };
    VkDescriptorSetLayout set_layout;
    VK(vkCreateDescriptorSetLayout(g->dev, &li, NULL, &set_layout));
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = PUSH };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pipe_layout;
    VK(vkCreatePipelineLayout(g->dev, &pli, NULL, &pipe_layout));
    VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod, .pName = "main" },
        .layout = pipe_layout };
    VkPipeline pipe;
    VK(vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe));
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 5 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool pool;
    VK(vkCreateDescriptorPool(g->dev, &dpi, NULL, &pool));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout };
    VkDescriptorSet set;
    VK(vkAllocateDescriptorSets(g->dev, &dai, &set));
    VkDescriptorBufferInfo infos[5];
    VkWriteDescriptorSet writes[5];
    for (int i = 0; i < 5; i++) {
        infos[i] = (VkDescriptorBufferInfo){ .buffer = bufs[i].buf, .offset = 0, .range = bufs[i].bytes };
        writes[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
            .dstBinding = (uint32_t)i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &infos[i] };
    }
    vkUpdateDescriptorSets(g->dev, 5, writes, 0, NULL);
    VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g->family };
    VkCommandPool cpool;
    VK(vkCreateCommandPool(g->dev, &cpi, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(g->dev, &cbai, &cmd));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH, push);
    vkCmdDispatch(cmd, groups, 1, 1);
    VK(vkEndCommandBuffer(cmd));
    VkSubmitInfo sub = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    VK(vkQueueSubmit(g->queue, 1, &sub, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(g->queue));
    (void)nbufs;
    vkDestroyCommandPool(g->dev, cpool, NULL);
    vkDestroyDescriptorPool(g->dev, pool, NULL);
    vkDestroyPipeline(g->dev, pipe, NULL);
    vkDestroyPipelineLayout(g->dev, pipe_layout, NULL);
    vkDestroyDescriptorSetLayout(g->dev, set_layout, NULL);
    vkDestroyShaderModule(g->dev, mod, NULL);
}

static int cmp_bf16(const uint16_t *got, const uint16_t *want, int n, const char *name) {
    int bad = 0;
    for (int i = 0; i < n; i++) if (got[i] != want[i]) bad++;
    if (bad) fprintf(stderr, "%s: %d/%d bf16 mismatch (first got %04x want %04x)\n",
                     name, bad, n, got[0], want[0]);
    else printf("%s: %d bf16 exact\n", name, n);
    return bad;
}

int main(int argc, char **argv) {
    if (argc != 6) DIE("usage: qmm_q4_parity qmm_bf16.spv qmm_f32.spv vec4.spv tile.spv tile_rows.spv");
    VkInstance inst;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t ndev = 0;
    VK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
    if (!ndev) DIE("no vulkan device");
    VkPhysicalDevice *devs = calloc(ndev, sizeof *devs);
    VK(vkEnumeratePhysicalDevices(inst, &ndev, devs));
    VkPhysicalDevice phys = devs[0];
    VkPhysicalDevice16BitStorageFeatures bits16 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    VkPhysicalDeviceFeatures2 feat2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &bits16 };
    vkGetPhysicalDeviceFeatures2(phys, &feat2);
    if (!bits16.storageBuffer16BitAccess || !feat2.features.shaderInt16) DIE("device lacks 16-bit storage");
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties *qps = calloc(nq, sizeof *qps);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qps);
    uint32_t family = 0;
    for (uint32_t i = 0; i < nq; i++) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }
    float prio = 1.f;
    VkDeviceQueueCreateInfo qi = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &prio };
    bits16.storageBuffer16BitAccess = VK_TRUE;
    feat2.features.shaderInt16 = VK_TRUE;
    feat2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &feat2,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi };
    Gpu gpu = { .family = family };
    VK(vkCreateDevice(phys, &dci, NULL, &gpu.dev));
    vkGetDeviceQueue(gpu.dev, family, 0, &gpu.queue);
    vkGetPhysicalDeviceMemoryProperties(phys, &gpu.mem);

    uint16_t *x = calloc((size_t)M * K, 2);
    uint32_t *w = calloc((size_t)N * (K / 8), 4);
    uint16_t *sc = calloc((size_t)N * (K / G), 2);
    uint16_t *bs = calloc((size_t)N * (K / G), 2);
    uint16_t *want = calloc((size_t)M * N, 2);
    float *want_f = calloc((size_t)M * N, 4);
    for (int i = 0; i < M * K; i++) x[i] = (uint16_t)(0x3c00 + (i * 17 % 200)); /* around 1.0 */
    for (int i = 0; i < N * (K / 8); i++) w[i] = 0x12345678u ^ (uint32_t)(i * 0x9e3779b9u);
    for (int i = 0; i < N * (K / G); i++) { sc[i] = 0x3c00; bs[i] = (uint16_t)(0x3f00 + i); }
    /* Gate 1: x[0]=+inf, first column's codes forced to 0, bias nonzero -> +inf, not NaN. */
    x[0] = 0x7f80;
    w[0] = 0;
    reference(x, w, sc, bs, want, want_f, 0);
    if (want[0] != 0x7f80) DIE("reference gate1 got %04x, want +inf", want[0]);

    int padded = (N + 31) / 32 * 32;
    uint8_t *tw = calloc((size_t)padded * (K / 2), 1);
    uint8_t *ts = calloc((size_t)padded * (K / 32), 1);
    uint8_t *tb = calloc((size_t)padded * (K / 32), 1);
    tile_bytes(tw, (uint8_t *)w, N, K, 16);
    tile_bytes(ts, (uint8_t *)sc, N, K, 2);
    tile_bytes(tb, (uint8_t *)bs, N, K, 2);

    Params push;
    memset(&push, 0, sizeof push);
    push.operation = 4;
    push.reduce_size = G;
    push.matrix_m = M;
    push.matrix_n = N;
    push.matrix_k = K;
    push.shape[0] = 1;
    push.count = M * N;
    push.output_size = M * N;

    struct { const char *name; int spv_i; int tiled; int rows; int f32; uint32_t threads; } cases[] = {
        { "qmm_bf16", 1, 0, 0, 0, M * N },
        { "qmm_f32", 2, 0, 0, 1, M * N },
        { "qmm_q4_vec4", 3, 0, 0, 0, M * N },
        { "qmm_q4_tile", 4, 1, 0, 0, M * N },
        { "qmm_q4_tile_rows", 5, 1, 1, 0, (uint32_t)(((M + 3) / 4) * (((N + 31) / 32) * 16)) },
    };
    int failed = 0;
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        size_t nw = 0;
        uint32_t *spv = load_spv(argv[cases[c].spv_i], &nw);
        size_t xbytes = (size_t)M * K * (cases[c].f32 ? 4 : 2);
        size_t wbytes = cases[c].tiled ? (size_t)padded * (K / 2) : (size_t)N * (K / 2);
        size_t pbytes = cases[c].tiled ? (size_t)padded * (K / 32) : (size_t)N * (K / 32);
        size_t obytes = (size_t)M * N * (cases[c].f32 ? 4 : 2);
        Buf b[5] = {
            make_buf(&gpu, xbytes), make_buf(&gpu, wbytes), make_buf(&gpu, pbytes),
            make_buf(&gpu, pbytes), make_buf(&gpu, obytes),
        };
        if (cases[c].f32) {
            float *xf = b[0].map;
            for (int i = 0; i < M * K; i++) xf[i] = widen(x[i]);
        } else memcpy(b[0].map, x, xbytes);
        memcpy(b[1].map, cases[c].tiled ? tw : (uint8_t *)w, wbytes);
        memcpy(b[2].map, cases[c].tiled ? ts : (uint8_t *)sc, pbytes);
        memcpy(b[3].map, cases[c].tiled ? tb : (uint8_t *)bs, pbytes);
        uint32_t groups = (cases[c].threads + 255) / 256;
        run_shader(&gpu, spv, nw, b, 5, &push, groups);
        if (cases[c].f32) {
            reference(x, w, sc, bs, want, want_f, 1);
            int bad = 0;
            float *got = b[4].map;
            for (int i = 0; i < M * N; i++) if (got[i] != want_f[i]) bad++;
            if (bad) { fprintf(stderr, "%s: %d f32 mismatch\n", cases[c].name, bad); failed++; }
            else printf("%s: %d f32 exact\n", cases[c].name, M * N);
        } else {
            reference(x, w, sc, bs, want, want_f, 0);
            failed += cmp_bf16(b[4].map, want, M * N, cases[c].name);
        }
        free(spv);
    }
    if (failed) DIE("%d case(s) failed", failed);
    printf("qmm_q4_parity PASS\n");
    return 0;
}

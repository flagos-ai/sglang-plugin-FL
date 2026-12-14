// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <musa.h>
#include <musa_runtime_api.h>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace deep_ep::intranode_ace {
void fused_unique_routing_kernel_launch(
    const void*, void*, int, int, int, int, musaStream_t);
void moe_unpermute_mask_kernel_launch(
    void*, const void*, const void*, const void*, void*, int, int, int, int, musaStream_t, int);
}

namespace {
constexpr char kLibrary[] =
    "/usr/local/lib/python3.10/dist-packages/deep_ep_cpp.cpython-310-x86_64-linux-gnu.so";
constexpr char kRoute[] =
    "_ZN7deep_ep13intranode_ace34fused_unique_routing_kernel_launchEPKvPviiiiP11MUstream_st";
constexpr char kCombine[] =
    "_ZN7deep_ep13intranode_ace32moe_unpermute_mask_kernel_launchEPvPKvS3_S3_S1_iiiiP11MUstream_sti";

struct KernelConfig {
    const char* file;
    const char* entry;
    unsigned threads;
    unsigned shared;
    int tile;
};
#include "glm52_deepep_local_config.h"

enum Path { kPass, kFlagTree, kFallback, kPathCount };
std::atomic<uint64_t> calls[2][kPathCount]{};

template <typename Fn>
Fn native(const char* symbol, Fn self) {
    auto* handle = dlopen(kLibrary, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL);
    auto fn = handle ? reinterpret_cast<Fn>(dlsym(handle, symbol)) : nullptr;
    if (!fn || fn == self) {
        throw std::runtime_error(std::string("Could not resolve native DeepEP launcher ") + symbol);
    }
    return fn;
}

struct Driver {
    decltype(&muCtxGetCurrent) context;
    decltype(&muModuleLoad) load;
    decltype(&muModuleGetFunction) function;
    decltype(&muLaunchKernel) launch;
};

const Driver& driver() {
    static const auto api = [] {
        void* handle = dlopen("libmusa.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            handle = dlopen("libmusa.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (!handle) {
            return Driver{};
        }
        return Driver{
            reinterpret_cast<decltype(&muCtxGetCurrent)>(dlsym(handle, "muCtxGetCurrent")),
            reinterpret_cast<decltype(&muModuleLoad)>(dlsym(handle, "muModuleLoad")),
            reinterpret_cast<decltype(&muModuleGetFunction)>(dlsym(handle, "muModuleGetFunction")),
            reinterpret_cast<decltype(&muLaunchKernel)>(dlsym(handle, "muLaunchKernel")),
        };
    }();
    return api;
}

bool launch(int variant, int gx, int gy, void** params, musaStream_t stream) {
    struct State {
        MUcontext context = nullptr;
        MUfunction functions[3]{};
    };
    static thread_local State state;
    const auto& api = driver();
    MUcontext context = nullptr;
    if (!api.context || !api.load || !api.function || !api.launch
        || api.context(&context) != MUSA_SUCCESS || !context) {
        return false;
    }
    if (state.context != context) {
        state = {};
        state.context = context;
    }
    auto& function = state.functions[variant];
    const auto& cfg = kKernels[variant];
    if (!function) {
        musaStreamCaptureStatus capture;
        const char* dir = std::getenv("SGLANG_FL_GLM52_DEEPEP_LOCAL_AOT_DIR");
        if (!dir || musaStreamIsCapturing(stream, &capture) != musaSuccess
            || capture != musaStreamCaptureStatusNone) {
            return false;
        }
        const std::string file = std::string(dir) + "/" + cfg.file;
        MUmodule module;
        if (api.load(&module, file.c_str()) != MUSA_SUCCESS
            || api.function(&function, module, cfg.entry) != MUSA_SUCCESS) {
            return false;
        }
    }
    auto status = api.launch(function, gx, gy, 1, cfg.threads, 1, 1, cfg.shared, stream, params, nullptr);
    if (status != MUSA_SUCCESS) {
        throw std::runtime_error("DeepEP local FlagTree launch failed with status " + std::to_string(status));
    }
    return true;
}

bool aligned(const void* pointer) {
    return pointer && reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

bool replace(const char* mode) {
    return mode && std::strcmp(mode, "replace") == 0;
}

void record(int index, Path path, int tokens, int hidden) {
    const auto count = calls[index][path].fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 2 || count % 512 == 0) {
        constexpr const char* paths[] = {"pass", "flagtree", "fallback"};
        std::fprintf(stderr, "[flagos_deepep%d] pid=%ld path=%s calls=%llu tokens=%d hidden=%d\n",
                     index == 0 ? 64 : 68, static_cast<long>(getpid()), paths[path],
                     static_cast<unsigned long long>(count), tokens, hidden);
    }
}
}  // namespace

extern "C" uint64_t flagos_glm52_deepep_local_calls(int op, int path) {
    if ((op != 64 && op != 68) || path < 0 || path >= kPathCount) {
        return 0;
    }
    return calls[op == 64 ? 0 : 1][path].load(std::memory_order_relaxed);
}

void deep_ep::intranode_ace::fused_unique_routing_kernel_launch(
    const void* topk, void* bitmap, int tokens, int slots, int experts, int peers, musaStream_t stream) {
    const char* mode = std::getenv("SGLANG_FL_GLM52_DEEPEP64");
    if (replace(mode) && tokens > 0 && slots == 8 && experts == 256 && peers == 8
        && stream && aligned(topk) && aligned(bitmap)) {
        MUdeviceptr global_scratch = 0;
        MUdeviceptr profile_scratch = 0;
        void* params[] = {&topk, &bitmap, &tokens, &global_scratch, &profile_scratch};
        const auto tile = kKernels[0].tile;
        if (launch(0, (tokens + tile - 1) / tile, 1, params, stream)) {
            record(0, kFlagTree, tokens, 0);
            return;
        }
    }
    if (mode) {
        record(0, replace(mode) ? kFallback : kPass, tokens, 0);
    }
    static const auto original = native(kRoute, &fused_unique_routing_kernel_launch);
    original(topk, bitmap, tokens, slots, experts, peers, stream);
}

void deep_ep::intranode_ace::moe_unpermute_mask_kernel_launch(
    void* output, const void* received, const void* row_map, const void* weights,
    void* output_weights, int tokens, int experts, int hidden, int topk, musaStream_t stream, int dtype) {
    const char* mode = std::getenv("SGLANG_FL_GLM52_DEEPEP68");
    if (replace(mode) && tokens > 0 && experts == 256 && (hidden == 6144 || hidden == 7168)
        && topk == 0 && !weights && !output_weights && dtype == 15 && stream
        && aligned(output) && aligned(received) && aligned(row_map)) {
        MUdeviceptr global_scratch = 0;
        MUdeviceptr profile_scratch = 0;
        void* params[] = {&output, &received, &row_map, &global_scratch, &profile_scratch};
        const int variant = hidden == 6144 ? 1 : 2;
        const auto tile = kKernels[variant].tile;
        if (launch(variant, (hidden + tile - 1) / tile, tokens, params, stream)) {
            record(1, kFlagTree, tokens, hidden);
            return;
        }
    }
    if (mode) {
        record(1, replace(mode) ? kFallback : kPass, tokens, hidden);
    }
    static const auto original = native(kCombine, &moe_unpermute_mask_kernel_launch);
    original(output, received, row_map, weights, output_weights, tokens, experts, hidden, topk, stream, dtype);
}

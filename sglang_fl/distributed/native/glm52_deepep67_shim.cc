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
void moe_permute_fp8_unified_kernel_launch(
    void*, const void*, void*, const void*, const void*, void*, void*, const void*,
    const void*, int, int, int, int, int, int, int, musaStream_t, int, int);
}

namespace {
constexpr char kDeepEp[] =
    "/usr/local/lib/python3.10/dist-packages/deep_ep_cpp.cpython-310-x86_64-linux-gnu.so";
constexpr char kSymbol[] =
    "_ZN7deep_ep13intranode_ace37moe_permute_fp8_unified_kernel_launch"
    "EPvPKvS1_S3_S3_S1_S1_S3_S3_iiiiiiiP11MUstream_stii";
constexpr int kFp8E4m3fn = 24;
constexpr int kFloat32 = 6;

struct KernelConfig {
    const char* file;
    const char* entry;
    unsigned threads;
    unsigned shared;
};
#include "glm52_deepep67_config.h"

using Launcher = decltype(&deep_ep::intranode_ace::moe_permute_fp8_unified_kernel_launch);
enum Path { kPass, kFlagTree, kDefault, kPathCount };
std::atomic<uint64_t> calls[kPathCount]{};

Launcher native_launcher() {
    static const auto original = [] {
        auto* library = dlopen(kDeepEp, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            throw std::runtime_error("DeepEP #67: loaded native extension not found");
        }
        auto fn = reinterpret_cast<Launcher>(dlsym(library, kSymbol));
        if (!fn || fn == &deep_ep::intranode_ace::moe_permute_fp8_unified_kernel_launch) {
            throw std::runtime_error("DeepEP #67: could not resolve the original launcher");
        }
        return fn;
    }();
    return original;
}

struct Driver {
    decltype(&muCtxGetCurrent) context = nullptr;
    decltype(&muModuleLoad) load = nullptr;
    decltype(&muModuleGetFunction) function = nullptr;
    decltype(&muLaunchKernel) launch = nullptr;
};

const Driver& driver() {
    static const Driver api = [] {
        for (const auto* name : {"libmusa.so.1", "libmusa.so"}) {
            if (auto* handle = dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
                return Driver{
                    reinterpret_cast<decltype(&muCtxGetCurrent)>(dlsym(handle, "muCtxGetCurrent")),
                    reinterpret_cast<decltype(&muModuleLoad)>(dlsym(handle, "muModuleLoad")),
                    reinterpret_cast<decltype(&muModuleGetFunction)>(dlsym(handle, "muModuleGetFunction")),
                    reinterpret_cast<decltype(&muLaunchKernel)>(dlsym(handle, "muLaunchKernel")),
                };
            }
        }
        return Driver{};
    }();
    return api;
}

MUfunction load_kernel(int variant, musaStream_t stream) {
    struct State {
        MUcontext context = nullptr;
        MUfunction function[2]{};
    };
    static thread_local State state;
    const auto& api = driver();
    MUcontext context = nullptr;
    if (!api.context || !api.load || !api.function || !api.launch
        || api.context(&context) != MUSA_SUCCESS || !context) {
        return nullptr;
    }
    if (state.context != context) {
        state = {};
        state.context = context;
    }
    if (state.function[variant]) {
        return state.function[variant];
    }
    musaStreamCaptureStatus capture;
    const auto* directory = std::getenv("SGLANG_FL_GLM52_DEEPEP67_AOT_DIR");
    if (!directory || musaStreamIsCapturing(stream, &capture) != musaSuccess
        || capture != musaStreamCaptureStatusNone) {
        return nullptr;
    }
    const auto& config = kKernels[variant];
    const auto filename = std::string(directory) + "/" + config.file;
    MUmodule module;
    auto status = api.load(&module, filename.c_str());
    if (status == MUSA_SUCCESS) {
        status = api.function(&state.function[variant], module, config.entry);
    }
    if (status != MUSA_SUCCESS) {
        std::fprintf(stderr, "[flagos_deepep67] module error=%d file=%s\n",
                     static_cast<int>(status), config.file);
        return nullptr;
    }
    return state.function[variant];
}

bool aligned(const void* address) {
    return address && reinterpret_cast<uintptr_t>(address) % 16 == 0;
}

void record(Path path, int tokens, int experts, int hidden, int scales, int local_experts,
            int topk, int rows, int token_dtype, int scale_dtype) {
    const uint64_t count = calls[path].fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 2 || count % 512 == 0) {
        constexpr const char* names[] = {"pass", "flagtree", "fallback"};
        std::fprintf(
            stderr,
            "[flagos_deepep67] pid=%ld path=%s calls=%llu tokens=%d experts=%d hidden=%d "
            "scales=%d local_experts=%d topk=%d rows=%d token_dtype=%d scale_dtype=%d\n",
            static_cast<long>(getpid()), names[path], static_cast<unsigned long long>(count),
            tokens, experts, hidden, scales, local_experts, topk, rows, token_dtype, scale_dtype);
    }
}
}  // namespace

extern "C" uint64_t flagos_glm52_deepep67_calls(int path) {
    return path >= 0 && path < kPathCount ? calls[path].load(std::memory_order_relaxed) : 0;
}

void deep_ep::intranode_ace::moe_permute_fp8_unified_kernel_launch(
    void* out_tokens, const void* in_tokens, void* out_scales, const void* in_scales,
    const void* row_map, void* out_ids, void* out_weights, const void* in_ids,
    const void* in_weights, int tokens, int experts, int hidden, int scales, int local_experts,
    int topk, int rows, musaStream_t stream, int token_dtype, int scale_dtype) {
    const auto* mode = std::getenv("SGLANG_FL_GLM52_DEEPEP67");
    auto path = kPass;
    if (mode && std::strcmp(mode, "replace") == 0) {
        path = kDefault;
        if (tokens > 0 && rows > 0 && experts == 256 && local_experts == 32 && topk == 8
            && (hidden == 6144 || hidden == 7168) && scales == hidden / 128
            && token_dtype == kFp8E4m3fn && scale_dtype == kFloat32 && stream
            && aligned(out_tokens) && aligned(in_tokens) && aligned(out_scales)
            && aligned(in_scales) && aligned(row_map) && aligned(out_ids)
            && aligned(out_weights) && aligned(in_ids) && aligned(in_weights)) {
            const int variant = hidden == 6144 ? 0 : 1;
            if (const auto fn = load_kernel(variant, stream)) {
                MUdeviceptr global_scratch = 0;
                MUdeviceptr profile_scratch = 0;
                void* params[] = {&out_tokens, &in_tokens, &out_scales, &in_scales, &row_map,
                                  &out_ids, &out_weights, &in_ids, &in_weights, &rows,
                                  &global_scratch, &profile_scratch};
                const auto& config = kKernels[variant];
                const auto result = driver().launch(fn, tokens, 1, 1, config.threads, 1, 1,
                                                    config.shared, stream, params, nullptr);
                if (result != MUSA_SUCCESS) {
                    throw std::runtime_error("DeepEP #67: FlagTree launch failed with status "
                                             + std::to_string(result));
                }
                record(kFlagTree, tokens, experts, hidden, scales, local_experts, topk, rows,
                       token_dtype, scale_dtype);
                return;
            }
        }
    }
    if (mode) {
        record(path, tokens, experts, hidden, scales, local_experts, topk, rows,
               token_dtype, scale_dtype);
    }
    native_launcher()(out_tokens, in_tokens, out_scales, in_scales, row_map, out_ids, out_weights,
                      in_ids, in_weights, tokens, experts, hidden, scales, local_experts, topk,
                      rows, stream, token_dtype, scale_dtype);
}

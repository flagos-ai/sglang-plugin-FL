// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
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

namespace deep_ep::layout {
void get_dispatch_layout(const int64_t*, int*, int*, int*, bool*, int, int, int, int, musaStream_t);
}
namespace deep_ep::internode_ll {
void clean_low_latency_buffer(int*, int, int*, int, musaStream_t);
}

namespace {
constexpr char kLibrary[] =
    "/usr/local/lib/python3.10/dist-packages/deep_ep_cpp.cpython-310-x86_64-linux-gnu.so";
constexpr char kLayout[] = "_ZN7deep_ep6layout19get_dispatch_layoutEPKlPiS3_S3_PbiiiiP11MUstream_st";
constexpr char kClean[] = "_ZN7deep_ep12internode_ll24clean_low_latency_bufferEPiiS1_iP11MUstream_st";

enum Stage { kResetCounts, kLayoutCounts, kClearBuffers, kStageCount };
enum Path { kPass, kFlagTree, kFallback, kPathCount };

struct KernelConfig {
    const char* file;
    const char* entry;
    unsigned threads;
    unsigned shared;
    unsigned tile;
};
#include "glm52_deepep_layout_clean_config.h"
static_assert(sizeof(kKernels) / sizeof(kKernels[0]) == kStageCount);

std::atomic<uint64_t> calls[2][kPathCount]{};

void* native_library() {
    static auto* handle = dlopen(kLibrary, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        throw std::runtime_error("Could not find the loaded DeepEP library");
    }
    return handle;
}

template <typename Fn>
Fn native(const char* symbol, Fn self = nullptr) {
    auto fn = reinterpret_cast<Fn>(dlsym(native_library(), symbol));
    if (!fn || fn == self) {
        throw std::runtime_error(std::string("Could not resolve native DeepEP symbol ") + symbol);
    }
    return fn;
}

struct Driver {
    decltype(&muCtxGetCurrent) context;
    decltype(&muModuleLoad) load;
    decltype(&muModuleGetFunction) function;
    decltype(&muModuleUnload) unload;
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
            reinterpret_cast<decltype(&muModuleUnload)>(dlsym(handle, "muModuleUnload")),
            reinterpret_cast<decltype(&muLaunchKernel)>(dlsym(handle, "muLaunchKernel")),
        };
    }();
    return api;
}

const MUfunction* prepare(musaStream_t stream) {
    struct State {
        MUcontext context = nullptr;
        MUfunction functions[kStageCount]{};
        bool ready = false;
    };
    static thread_local State state;
    const auto& api = driver();
    MUcontext context = nullptr;
    if (!api.context || !api.load || !api.function || !api.unload || !api.launch
        || api.context(&context) != MUSA_SUCCESS || !context) {
        return nullptr;
    }
    if (state.context != context) {
        state = {};
        state.context = context;
    }
    if (state.ready) {
        return state.functions;
    }
    const char* dir = std::getenv("SGLANG_FL_GLM52_DEEPEP_LAYOUT_CLEAN_AOT_DIR");
    musaStreamCaptureStatus capture;
    if (!dir || musaStreamIsCapturing(stream, &capture) != musaSuccess
        || capture != musaStreamCaptureStatusNone) {
        return nullptr;
    }
    MUmodule modules[kStageCount]{};
    for (int stage = 0; stage < kStageCount; ++stage) {
        const auto& cfg = kKernels[stage];
        const std::string file = std::string(dir) + "/" + cfg.file;
        if (api.load(&modules[stage], file.c_str()) != MUSA_SUCCESS
            || api.function(&state.functions[stage], modules[stage], cfg.entry) != MUSA_SUCCESS) {
            for (auto module : modules) {
                if (module) {
                    api.unload(module);
                }
            }
            return nullptr;
        }
    }
    state.ready = true;
    return state.functions;
}

void launch(const MUfunction* functions, Stage stage, int elements, musaStream_t stream, void** params) {
    const auto& cfg = kKernels[stage];
    const unsigned grid = (elements - 1) / cfg.tile + 1;
    const auto status = driver().launch(functions[stage], grid, 1, 1, cfg.threads, 1, 1,
                                        cfg.shared, stream, params, nullptr);
    if (status != MUSA_SUCCESS) {
        throw std::runtime_error(std::string("DeepEP FlagTree launch failed in ") + cfg.entry
                                 + " with status " + std::to_string(status));
    }
}

bool aligned(const void* pointer) {
    return pointer && reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

bool replace(const char* mode) {
    return mode && std::strcmp(mode, "replace") == 0;
}

void record(int op, Path path, int count0, int count1) {
    const auto count = calls[op == 58 ? 0 : 1][path].fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 2 || count % 512 == 0) {
        constexpr const char* paths[] = {"pass", "flagtree", "fallback"};
        std::fprintf(stderr, "[flagos_deepep%d] pid=%ld path=%s calls=%llu n0=%d n1=%d\n",
                     op, static_cast<long>(getpid()), paths[path], static_cast<unsigned long long>(count),
                     count0, count1);
    }
}
}  // namespace

extern "C" uint64_t flagos_glm52_deepep_layout_clean_calls(int op, int path) {
    if ((op != 58 && op != 72) || path < 0 || path >= kPathCount) {
        return 0;
    }
    return calls[op == 58 ? 0 : 1][path].load(std::memory_order_relaxed);
}

void deep_ep::layout::get_dispatch_layout(
    const int64_t* topk, int* rank_counts, int* rdma_counts, int* expert_counts, bool* membership,
    int tokens, int slots, int peers, int experts, musaStream_t stream) {
    const char* mode = std::getenv("SGLANG_FL_GLM52_DEEPEP72");
    if (replace(mode) && tokens > 0 && tokens <= 16384 && slots == 8 && peers == 8 && experts == 256
        && !rdma_counts && aligned(topk) && aligned(rank_counts) && aligned(expert_counts) && aligned(membership)) {
        if (const auto* functions = prepare(stream)) {
            MUdeviceptr scratch = 0;
            MUdeviceptr profiling = 0;
            void* reset[] = {&rank_counts, &expert_counts, &scratch, &profiling};
            launch(functions, kResetCounts, 1, stream, reset);
            void* count[] = {&topk, &rank_counts, &expert_counts, &membership, &tokens, &scratch, &profiling};
            launch(functions, kLayoutCounts, tokens, stream, count);
            record(72, kFlagTree, tokens, peers);
            return;
        }
    }
    if (mode) {
        record(72, replace(mode) ? kFallback : kPass, tokens, peers);
    }
    static const auto original = native(kLayout, &get_dispatch_layout);
    original(topk, rank_counts, rdma_counts, expert_counts, membership, tokens, slots, peers, experts, stream);
}

void deep_ep::internode_ll::clean_low_latency_buffer(
    int* buffer0, int length0, int* buffer1, int length1, musaStream_t stream) {
    const char* mode = std::getenv("SGLANG_FL_GLM52_DEEPEP58");
    if (!replace(mode)) {
        if (mode) {
            record(58, kPass, length0, length1);
        }
        static const auto original = native(kClean, &clean_low_latency_buffer);
        original(buffer0, length0, buffer1, length1, stream);
        return;
    }

    // Every PE must enter the same pair of collectives in the same order.
    static const auto peers = native<int (*)()>("nvshmem_n_pes");
    static const auto barrier = native<void (*)(musaStream_t)>("nvshmemx_barrier_all_on_stream");
    const auto* functions = prepare(stream);
    if (!functions || peers() != 8 || !aligned(buffer0) || !aligned(buffer1)
        || length0 <= 0 || length1 <= 0) {
        throw std::runtime_error("DeepEP #58 trial requires prepared FlagTree code and matching EP8 buffers");
    }
    MUdeviceptr scratch = 0;
    MUdeviceptr profiling = 0;
    void* clear[] = {&buffer0, &length0, &buffer1, &length1, &scratch, &profiling};
    barrier(stream);
    launch(functions, kClearBuffers, std::max(length0, length1), stream, clear);
    barrier(stream);
    const auto error = musaGetLastError();
    if (error != musaSuccess) {
        throw std::runtime_error(std::string("DeepEP #58 barrier launch failed: ") + musaGetErrorString(error));
    }
    record(58, kFlagTree, length0, length1);
}

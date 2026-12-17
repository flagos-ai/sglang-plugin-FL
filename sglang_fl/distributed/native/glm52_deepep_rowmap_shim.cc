// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cstddef>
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
void make_row_id_map_kernel_launch(
    const void*, void*, int, int, int*, int*, std::size_t, int*, int*, std::size_t, musaStream_t);
}

namespace {
constexpr char kLibrary[] =
    "/usr/local/lib/python3.10/dist-packages/deep_ep_cpp.cpython-310-x86_64-linux-gnu.so";
constexpr char kSymbol[] =
    "_ZN7deep_ep13intranode_ace29make_row_id_map_kernel_launchEPKvPviiPiS4_mS4_S4_mP11MUstream_st";
constexpr int kExperts = 256;
constexpr int kTokenTile = 256;
constexpr int kScanTile = 1024;

enum Stage { kCountRows, kWriteRows, kScanSingle, kScanBlocks, kAddPrefixes, kStageCount };
enum Path { kPass, kFlagTree, kFallback, kPathCount };

struct KernelConfig {
    const char* file;
    const char* entry;
    unsigned threads;
    unsigned shared;
};
#include "glm52_deepep_rowmap_config.h"
static_assert(sizeof(kKernels) / sizeof(kKernels[0]) == kStageCount);

std::atomic<uint64_t> calls[kPathCount][2]{};

using Launcher = decltype(&deep_ep::intranode_ace::make_row_id_map_kernel_launch);

Launcher native_launcher() {
    auto* handle = dlopen(kLibrary, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL);
    auto fn = handle ? reinterpret_cast<Launcher>(dlsym(handle, kSymbol)) : nullptr;
    if (!fn || fn == &deep_ep::intranode_ace::make_row_id_map_kernel_launch) {
        throw std::runtime_error("Could not resolve native DeepEP row map launcher");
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
    const char* dir = std::getenv("SGLANG_FL_GLM52_DEEPEP_ROWMAP_AOT_DIR");
    musaStreamCaptureStatus capture;
    if (!dir || musaStreamIsCapturing(stream, &capture) != musaSuccess
        || capture != musaStreamCaptureStatusNone) {
        return nullptr;
    }

    // Resolve every stage before submitting work to the caller's communication stream.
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

void launch(const MUfunction* functions, Stage stage, int gx, int gy, musaStream_t stream, void** params) {
    const auto& cfg = kKernels[stage];
    auto status = driver().launch(functions[stage], gx, gy, 1, cfg.threads, 1, 1,
                                  cfg.shared, stream, params, nullptr);
    if (status != MUSA_SUCCESS) {
        throw std::runtime_error(std::string("DeepEP FlagTree row map launch failed in ") + cfg.entry
                                 + " with status " + std::to_string(status));
    }
}

bool aligned(const void* ptr) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
}

void record(Path path, int tokens, int scan_blocks) {
    const auto count = calls[path][scan_blocks > 1].fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 2 || count % 512 == 0) {
        constexpr const char* paths[] = {"pass", "flagtree", "fallback"};
        std::fprintf(stderr, "[flagos_deepep_rowmap] pid=%ld path=%s calls=%llu tokens=%d scan_blocks=%d\n",
                     static_cast<long>(getpid()), paths[path], static_cast<unsigned long long>(count),
                     tokens, scan_blocks);
    }
}
}  // namespace

extern "C" uint64_t flagos_glm52_deepep_rowmap_calls(int path, int multi_block) {
    if (path < 0 || path >= kPathCount || multi_block < 0 || multi_block > 1) {
        return 0;
    }
    return calls[path][multi_block].load(std::memory_order_relaxed);
}

void deep_ep::intranode_ace::make_row_id_map_kernel_launch(
    const void* bitmap, void* rows, int tokens, int experts, int* counts, int* prefix,
    std::size_t capacity, int* block_sums, int* block_prefix, std::size_t scan_capacity, musaStream_t stream) {
    const char* mode = std::getenv("SGLANG_FL_GLM52_DEEPEP_ROWMAP");
    const bool replace = mode && std::strcmp(mode, "replace") == 0;
    int scan_blocks = 0;
    constexpr int max_tokens = kTokenTile * kScanTile * kScanTile / kExperts;
    if (replace && tokens > 0 && tokens <= max_tokens && experts == kExperts && stream
        && aligned(bitmap) && aligned(rows) && aligned(counts) && aligned(prefix)) {
        int words = experts / 32;
        int chunks = (tokens + kTokenTile - 1) / kTokenTile;
        int size = chunks * experts;
        scan_blocks = (size + kScanTile - 1) / kScanTile;
        const bool multi_block = scan_blocks > 1;
        if (static_cast<std::size_t>(size) <= capacity
            && (!multi_block || (static_cast<std::size_t>(scan_blocks) <= scan_capacity
                                  && aligned(block_sums) && aligned(block_prefix)))) {
            if (const auto* functions = prepare(stream)) {
                MUdeviceptr global_scratch = 0;
                MUdeviceptr profile_scratch = 0;
                void* count_rows[] = {&bitmap, &counts, &tokens, &words, &chunks, &global_scratch, &profile_scratch};
                launch(functions, kCountRows, experts, chunks, stream, count_rows);
                if (multi_block) {
                    void* scan[] = {&counts, &prefix, &block_sums, &size, &global_scratch, &profile_scratch};
                    launch(functions, kScanBlocks, scan_blocks, 1, stream, scan);
                    void* scan_totals[] = {&block_sums, &block_prefix, &scan_blocks, &global_scratch, &profile_scratch};
                    launch(functions, kScanSingle, 1, 1, stream, scan_totals);
                    void* add[] = {&prefix, &block_prefix, &size, &global_scratch, &profile_scratch};
                    launch(functions, kAddPrefixes, scan_blocks, 1, stream, add);
                } else {
                    void* scan[] = {&counts, &prefix, &size, &global_scratch, &profile_scratch};
                    launch(functions, kScanSingle, 1, 1, stream, scan);
                }
                void* write_rows[] = {&bitmap, &rows, &prefix, &tokens, &experts, &words, &chunks,
                                      &global_scratch, &profile_scratch};
                launch(functions, kWriteRows, experts, chunks, stream, write_rows);
                record(kFlagTree, tokens, scan_blocks);
                return;
            }
        }
    }
    if (mode) {
        record(replace ? kFallback : kPass, tokens, scan_blocks);
    }
    static const auto original = native_launcher();
    original(bitmap, rows, tokens, experts, counts, prefix, capacity, block_sums, block_prefix, scan_capacity, stream);
}

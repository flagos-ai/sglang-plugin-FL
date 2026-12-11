// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>

#include <acl/acl_base.h>
#include <aclnn/aclnn_base.h>
#include <aclnnop/aclnn_fused_infer_attention_score_v3.h>

namespace {

template <std::size_t Rank>
aclTensor *dense_tensor(void *data, aclDataType dtype, const std::array<int64_t, Rank> &shape) {
    std::array<int64_t, Rank> strides{};
    int64_t stride = 1;
    for (std::size_t i = Rank; i > 0; --i) {
        strides[i - 1] = stride;
        stride *= shape[i - 1];
    }
    return aclCreateTensor(
        shape.data(), Rank, dtype, strides.data(), 0, ACL_FORMAT_ND,
        shape.data(), Rank, data);
}

struct Attention {
    aclTensor *query = nullptr;
    aclTensor *key = nullptr;
    aclTensor *value = nullptr;
    aclTensor *mask = nullptr;
    aclTensor *output = nullptr;
    aclTensorList *keys = nullptr;
    aclTensorList *values = nullptr;
    aclOpExecutor *executor = nullptr;
    uint64_t workspace_size = 0;

    ~Attention() {
        if (executor) aclDestroyAclOpExecutor(executor);
        // An aclTensorList owns its member descriptors. Fall back to
        // destroying the individual tensors when list construction failed.
        if (keys) {
            aclDestroyTensorList(keys);
        } else if (key) {
            aclDestroyTensor(key);
        }
        if (values) {
            aclDestroyTensorList(values);
        } else if (value) {
            aclDestroyTensor(value);
        }
        for (auto *tensor : {query, mask, output}) {
            if (tensor) aclDestroyTensor(tensor);
        }
    }
};

}  // namespace

extern "C" int sglang_fl_fia_prepare(
    void *query, void *key, void *value, void *blocked_mask, void *output,
    int64_t query_len, int64_t kv_len, int64_t query_heads, int64_t kv_heads,
    int64_t head_dim, double scale, void **plan, uint64_t *workspace_size) {
    std::unique_ptr<Attention> attention(new (std::nothrow) Attention());
    if (!attention) return ACL_ERROR_BAD_ALLOC;
    const std::array<int64_t, 4> query_shape{1, query_len, query_heads, head_dim};
    const std::array<int64_t, 4> kv_shape{1, kv_len, kv_heads, head_dim};
    attention->query = dense_tensor(query, ACL_BF16, query_shape);
    attention->key = dense_tensor(key, ACL_BF16, kv_shape);
    attention->value = dense_tensor(value, ACL_BF16, kv_shape);
    attention->output = dense_tensor(output, ACL_BF16, query_shape);
    if (blocked_mask) {
        const std::array<int64_t, 2> mask_shape{query_len, kv_len};
        attention->mask = dense_tensor(blocked_mask, ACL_BOOL, mask_shape);
        if (!attention->mask) return ACL_ERROR_INVALID_PARAM;
    }
    if (!attention->query || !attention->key || !attention->value || !attention->output) {
        return ACL_ERROR_INVALID_PARAM;
    }

    const aclTensor *keys[] = {attention->key};
    const aclTensor *values[] = {attention->value};
    attention->keys = aclCreateTensorList(keys, 1);
    attention->values = aclCreateTensorList(values, 1);
    if (!attention->keys || !attention->values) return ACL_ERROR_INVALID_PARAM;

    char layout[] = "BSND";
    constexpr int64_t unlimited_window = std::numeric_limits<int32_t>::max();
    int status = aclnnFusedInferAttentionScoreV3GetWorkspaceSize(
        attention->query, attention->keys, attention->values, nullptr, attention->mask,
        nullptr, nullptr,                             // Use the full dense Q and KV lengths.
        nullptr, nullptr, nullptr, nullptr, nullptr,  // Quantization.
        nullptr, nullptr, nullptr, nullptr, nullptr,  // Anti-quantization, pages and padding.
        nullptr, nullptr, nullptr, nullptr,           // Separate K/V anti-quantization.
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,  // Shared prefix and RoPE.
        query_heads, scale, unlimited_window, unlimited_window, layout, kv_heads,
        0, 0, 0, 0, false, 0, 0, attention->output, nullptr,
        &attention->workspace_size, &attention->executor);
    if (status != ACL_SUCCESS) return status;
    status = aclSetAclOpExecutorRepeatable(attention->executor);
    if (status != ACL_SUCCESS) return status;

    *workspace_size = attention->workspace_size;
    *plan = attention.release();
    return ACL_SUCCESS;
}

extern "C" int sglang_fl_fia_enqueue(void *plan, void *workspace, aclrtStream stream) {
    auto *attention = static_cast<Attention *>(plan);
    return aclnnFusedInferAttentionScoreV3(
        workspace, attention->workspace_size, attention->executor, stream);
}

extern "C" void sglang_fl_fia_destroy(void *plan) {
    delete static_cast<Attention *>(plan);
}

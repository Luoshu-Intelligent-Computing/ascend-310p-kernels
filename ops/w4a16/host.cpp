#include <torch/library.h>
#include <ATen/ATen.h>
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_k2_w4.h"
#include "aclrtlaunch_k2_profile.h"
#include "tiling.h"

namespace {
template<k2::Stage S, bool Profile = false>
at::Tensor launch(const at::Tensor &x, const at::Tensor &p, const at::Tensor &s, int64_t prefix) {
    for (const auto *t : {&x, &p, &s}) {
        TORCH_CHECK(t->device() == x.device() && x.device().index() == 0 && t->dim() == 2 &&
                    t->is_contiguous() && t->storage_offset() == 0 &&
                    at_npu::native::custom_ops::get_npu_format(*t) == ACL_FORMAT_ND,
                    "expected compact ND matrices on logical npu:0");
    }
    const auto k = x.size(1), n = p.size(0);
    TORCH_CHECK(k > 0 && k % k2::Group == 0, "K must be a positive multiple of 128");
    TORCH_CHECK(k == 128 || k == 2304 || k == 3072, "unsupported K");
    TORCH_CHECK(S == k2::Gemv ? (n == 16 || n == 2304 || n == 3072 || n == 4096) : n == 1,
                "unsupported number of rows for stage");
    TORCH_CHECK(x.size(0) == 1 && x.scalar_type() == at::kHalf && p.scalar_type() == at::kByte &&
                s.scalar_type() == at::kHalf && p.size(1) == k/2 && s.size(0) == n &&
                s.size(1) == k/k2::Group, "expected x[1,K], packed[N,K/2], scales[N,K/128]");
    const k2::Tiling t{int32_t(k), int32_t(S == k2::Gemv ? n/k2::Rows : 1), S};
    // Dot also writes one aligned 32-byte block; expose only its first lane.
    auto out = at::empty({1, S == k2::Dot ? k2::Rows : S == k2::Gemv ? n : k}, x.options());
    auto stream = c10_npu::getCurrentNPUStream(0).stream(false);
    at_npu::native::OpCommand::RunOpApi("k2_w4", [=]() -> int {
        if constexpr (Profile) {
            return ACLRT_LAUNCH_KERNEL(k2_profile)(8, stream, x.data_ptr(), p.data_ptr(),
                s.data_ptr(), out.data_ptr(), t.k, t.tiles, int32_t(prefix));
        }
        return ACLRT_LAUNCH_KERNEL(k2_w4)(S == k2::Gemv ? 8 : 1, stream, x.data_ptr(),
            p.data_ptr(), s.data_ptr(), out.data_ptr(), t.k, t.tiles, t.stage);
    });
    if constexpr (S == k2::Dot) return out.narrow(1, 0, 1);
    return out;
}

template<k2::Stage S>
at::Tensor run(const at::Tensor &x, const at::Tensor &p, const at::Tensor &s) {
    return launch<S>(x, p, s, 5);
}

at::Tensor profile(const at::Tensor &x, const at::Tensor &p, const at::Tensor &s, int64_t prefix) {
    TORCH_CHECK(prefix == 1 || prefix == 2 || (prefix >= 8 && prefix < 16),
                "expected resident-compute, transfer-only or a block timing bucket");
    return launch<k2::Gemv, true>(x, p, s, prefix);
}
}

TORCH_LIBRARY(k2_w4, m) {
    m.def("profile(Tensor x, Tensor packed, Tensor scales, int prefix) -> Tensor");
    m.def("unpack(Tensor x, Tensor packed, Tensor scales) -> Tensor");
    m.def("dequant(Tensor x, Tensor packed, Tensor scales) -> Tensor");
    m.def("dot(Tensor x, Tensor packed, Tensor scales) -> Tensor");
    m.def("gemv(Tensor x, Tensor packed, Tensor scales) -> Tensor");
}
TORCH_LIBRARY_IMPL(k2_w4, PrivateUse1, m) {
    m.impl("profile", TORCH_FN(profile));
    m.impl("unpack", TORCH_FN(run<k2::Unpack>));
    m.impl("dequant", TORCH_FN(run<k2::Dequant>));
    m.impl("dot", TORCH_FN(run<k2::Dot>));
    m.impl("gemv", TORCH_FN(run<k2::Gemv>));
}

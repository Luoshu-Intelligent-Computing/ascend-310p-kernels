#include "aclrtlaunch_k2e_unpack.h"
#include "aclrtlaunch_k2e_copy.h"

namespace {
template<bool Decode>
at::Tensor k2e_run(const at::Tensor& packed, const at::Tensor& mode, at::Tensor out) {
    for (const auto* t : std::initializer_list<const at::Tensor*>{&packed,&mode,&out}) {
        TORCH_CHECK(t->device()==packed.device() && t->device().index()==0 && t->is_contiguous() &&
                    t->storage_offset()==0 && at_npu::native::custom_ops::get_npu_format(*t)==ACL_FORMAT_ND,
                    "expected compact ND probe tensors on npu:0");
    }
    TORCH_CHECK(packed.dim()==2 && packed.scalar_type()==at::kByte, "expected packed uint8 matrix");
    const int64_t k=2*packed.size(1), n=packed.size(0);
    TORCH_CHECK((k==2304 || k==3072) && (n==2304 || n==3072 || n==4096), "unsupported probe shape");
    TORCH_CHECK(mode.scalar_type()==at::kInt && mode.numel()==1 && out.scalar_type()==at::kByte &&
                out.dim()==1 && out.numel()==n/k2::Rows*(Decode ? 64 : 32), "invalid control or witness storage");
    auto stream=c10_npu::getCurrentNPUStream(0).stream(false);
    at_npu::native::OpCommand::RunOpApi(Decode ? "k2e_unpack" : "k2e_copy", [=]() -> int {
        if constexpr (Decode) return ACLRT_LAUNCH_KERNEL(k2e_unpack)(8,stream,packed.data_ptr(),mode.data_ptr(),
            out.data_ptr(),int32_t(k),int32_t(n/k2::Rows));
        return ACLRT_LAUNCH_KERNEL(k2e_copy)(8,stream,packed.data_ptr(),mode.data_ptr(),
            out.data_ptr(),int32_t(k),int32_t(n/k2::Rows));
    });
    return out;
}
}
TORCH_LIBRARY(k2e, m) {
    m.def("unpack(Tensor packed, Tensor mode, Tensor(a!) out) -> Tensor(a!)");
    m.def("copy(Tensor packed, Tensor mode, Tensor(a!) out) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(k2e, PrivateUse1, m) {
    m.impl("unpack", TORCH_FN(k2e_run<true>));
    m.impl("copy", TORCH_FN(k2e_run<false>));
}

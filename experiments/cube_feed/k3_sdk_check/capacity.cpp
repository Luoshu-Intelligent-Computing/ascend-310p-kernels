#include "tiling/platform/platform_ascendc.h"
#include <cstdio>

int main() {
    using namespace platform_ascendc;
    const auto *soc = PlatformAscendCManager::GetInstance("Ascend310P3");
    if (!soc) return 1;
    uint64_t l1 = 0, ub = 0;
    soc->GetCoreMemSize(CoreMemType::L1, l1);
    soc->GetCoreMemSize(CoreMemType::UB, ub);
    std::printf("Ascend310P3 SDK profile: L1=%llu UB=%llu bytes\n",
                static_cast<unsigned long long>(l1), static_cast<unsigned long long>(ub));
}

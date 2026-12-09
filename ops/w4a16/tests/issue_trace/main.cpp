// g++ -std=c++17 -Iops/w4a16/tests/issue_trace ops/w4a16/tests/issue_trace/main.cpp -o /tmp/k2d-count
#include "../../kernel.cpp"
#include <iostream>

int main() {
    const std::map<std::string,long> predicted{{"ALL",75},{"Adds",7},{"Cast",108},{"Duplicate",37},
        {"Mul",18},{"Muls",36},{"V",342},{"VMLA",72},{"lut_store64",128},{"pad_gather",18},
        {"pair_gather",36},{"read",37},{"reduce",54},{"write",18}};
    for (block=0; block<8; ++block) {
        calls.clear(); lanes.clear();
        k2_w4(nullptr,nullptr,nullptr,nullptr,2304,144,k2::Gemv);
        if (block==0 || calls!=predicted)
            for (const auto& [key,n] : calls) std::cout << block << ' ' << key << ' ' << n << ' ' << lanes[key] << '\n';
        if (calls!=predicted || lanes["pair_gather"]!=331776 || lanes["VMLA"]!=663552 ||
            lanes["Cast"]!=663552+5184+288 || lanes["read"]!=331776+10368+4608 || lanes["write"]!=576) return 1;
    }
}

#pragma once
#include <stddef.h>
#include <stdint.h>

namespace k2 {
enum Stage : int32_t { Unpack, Dequant, Dot, Gemv };
constexpr int32_t Group = 128, Rows = 16;
// Flattened into three int32 launch arguments (no device-side host pointers).
struct Tiling { int32_t k, tiles, stage; };
static_assert(sizeof(Tiling) == 12);
static_assert(offsetof(Tiling, k) == 0 && __is_same(decltype(Tiling::k), int32_t));
static_assert(offsetof(Tiling, tiles) == 4 && __is_same(decltype(Tiling::tiles), int32_t));
static_assert(offsetof(Tiling, stage) == 8 && __is_same(decltype(Tiling::stage), int32_t));
}

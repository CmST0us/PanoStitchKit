#ifndef PANOSTITCHKIT_SRC_INT128_HPP
#define PANOSTITCHKIT_SRC_INT128_HPP

// 时间戳换算需要在 int64 乘法上保留全部精度，因此使用编译器提供的 128 位
// 整数扩展。`__int128` 不属于 ISO C++，GCC 的 -Wpedantic 会为每一次出现都
// 报警；`__extension__` 是 GCC/Clang 共同支持的抑制方式，把它集中在一个别名
// 上即可让各平台都保持零警告构建。
#if defined(__SIZEOF_INT128__)
__extension__ typedef __int128 PanoStitchKitInt128;
#else
#error "PanoStitchKit 需要编译器提供 128 位整数扩展（__int128）"
#endif

#endif  // PANOSTITCHKIT_SRC_INT128_HPP

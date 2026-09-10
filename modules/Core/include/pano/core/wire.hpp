#pragma once

// protobuf 线格式的只读解码。
//
// 这里**不**做 schema：它只把字节流切成 (字段号, 线类型, 值) 三元组。
// 字段的含义由调用方按自己的 schema 解释——同一段字节在不同产品的
// schema 下含义不同，把 schema 编进解码器就得为每个产品改这里。
//
// 全程不信任输入。截断的 varint、越界的长度、超出范围的字段号都返回
// 错误而不是读越界：这些字节来自媒体文件，可以是损坏的。
//
// 不支持 group（线类型 3/4）。它在 proto2 里已废弃，本项目遇到的
// schema 都不用；静默跳过会让后面的字段整体错位，所以显式拒绝。

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::wire {

enum class WireType : std::uint8_t {
    varint = 0,
    fixed64 = 1,
    lengthDelimited = 2,
    fixed32 = 5,
};

// 一个字段。scalar 只对 varint 有意义；bytes/size 只对其余三种有意义，
// 且指向调用方提供的缓冲——不拥有它，生存期由调用方保证。
struct Field {
    std::uint32_t number = 0;
    WireType type = WireType::varint;
    std::uint64_t scalar = 0;
    const std::uint8_t* bytes = nullptr;
    std::size_t size = 0;
};

// 把一段字节切成字段。顺序保持原样：重复字段按出现次序排列。
Result<std::vector<Field>> decodeFields(std::span<const std::uint8_t> data);

// 第一个匹配的字段，找不到返回 nullptr。给了 type 就同时匹配线类型
// ——同一个字段号在损坏的数据里可能带着别的线类型出现。
const Field* firstField(const std::vector<Field>& fields, std::uint32_t number,
                        std::optional<WireType> type = std::nullopt);

// 小端读取。protobuf 的 fixed32/fixed64 一律小端，与主机字节序无关。
float readFloat32(const std::uint8_t* bytes) noexcept;
double readFloat64(const std::uint8_t* bytes) noexcept;

// packed 的 float 数组。field 为 nullptr 返回空向量而不是错误——
// 字段缺失是合法的，长度不是 4 的倍数或含非有限值才是错误。
Result<std::vector<float>> packedFloat32(const Field* field);

// proto3 的隐式 presence：标量字段的默认零值不会被序列化。
//
// 调用方已经通过外层 message 确认这个字段该存在时，wire 里找不到必须按
// 生成代码的 getter 语义读成 0，而不是判成“缺项”。两者的区别在标定数据
// 上是致命的：一个是“这台设备的这项参数是 0”，另一个是“这份标定不完整”。
Result<float> proto3Float32(const std::vector<Field>& fields,
                            std::uint32_t number);

// 显式 presence 的读法：字段必须存在，且必须是有限值。
std::optional<float> presentFloat32(const std::vector<Field>& fields,
                                    std::uint32_t number);

}  // namespace pano::wire

#pragma once

// ISO base media file format 的只读盒子遍历与样本定位。
//
// 这里只做容器层的事：走盒子树、解样本表、把"第 n 个样本在文件的哪个字节
// 范围"算出来。样本里装的是什么，容器不关心——这是它能被相机插件、编解码
// provider 和工具共用的前提。
//
// 读取通过 RandomAccessSource 抽象，因为同一份解析要同时服务于内存里的
// 一段字节和磁盘上的一个文件。它不持有资源，也不做缓存：缓存策略属于
// 调用方，不同调用方的取舍不同。
//
// 全程不信任输入。每一个长度、偏移和计数都对源的实际大小校验过——媒体
// 文件是外部数据，损坏的样本表可以指向文件之外。

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <span>
#include <string>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::containers::isobmff {

// 把四个字符拼成盒子类型。大端，与文件里的字节序一致。
constexpr std::uint32_t fourcc(char a, char b, char c, char d) noexcept {
    return (static_cast<std::uint32_t>(static_cast<unsigned char>(a)) << 24U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(b)) << 16U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(c)) << 8U) |
           static_cast<std::uint32_t>(static_cast<unsigned char>(d));
}

// 随机访问的字节源。read 越界返回 false，不抛异常也不部分读。
class RandomAccessSource {
public:
    virtual ~RandomAccessSource() = default;
    virtual std::uint64_t size() const noexcept = 0;
    virtual bool read(std::uint64_t offset, void* destination,
                      std::size_t count) const = 0;
};

class MemorySource final : public RandomAccessSource {
public:
    MemorySource(const std::uint8_t* data, std::size_t size) noexcept
        : data_(data), size_(size) {}
    explicit MemorySource(std::span<const std::uint8_t> bytes) noexcept
        : data_(bytes.data()), size_(bytes.size()) {}

    std::uint64_t size() const noexcept override { return size_; }
    bool read(std::uint64_t offset, void* destination,
              std::size_t count) const override;

private:
    const std::uint8_t* data_;
    std::size_t size_;
};

// 不拥有流。调用方保证流在本对象的生存期内有效且可 seek。
class FileSource final : public RandomAccessSource {
public:
    FileSource(std::istream& stream, std::uint64_t size) noexcept
        : stream_(stream), size_(size) {}

    std::uint64_t size() const noexcept override { return size_; }
    bool read(std::uint64_t offset, void* destination,
              std::size_t count) const override;

private:
    std::istream& stream_;
    std::uint64_t size_;
};

// 一个样本在文件里的位置，以及它来自哪条轨道的第几个样本。
// track 是**源文件里的轨道序号**，不是被接受的轨道的序号——诊断时需要
// 能指回原始文件。
struct SampleReference {
    std::uint64_t offset = 0;
    std::uint32_t size = 0;
    std::size_t track = 0;
    std::size_t sample = 0;
};

struct SampleIndex {
    std::vector<SampleReference> samples;
    // 实际被接受的轨道数。
    std::size_t trackCount = 0;
};

// 找出所有 stsd 样本条目类型落在 acceptedTypes 里的轨道，返回它们的样本。
//
// maxTracks 限制接受多少条这样的轨道；超出的被忽略而不是报错——多出来的
// 轨道通常是同一份数据的另一种封装，取前几条与参考实现一致。
Result<SampleIndex> findSamples(const RandomAccessSource& source,
                                std::span<const std::uint32_t> acceptedTypes,
                                std::size_t maxTracks);

// 按引用读出样本字节。
Result<std::vector<std::uint8_t>> readSample(const RandomAccessSource& source,
                                             const SampleReference& reference);

}  // namespace pano::containers::isobmff

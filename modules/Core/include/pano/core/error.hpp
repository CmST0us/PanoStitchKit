#pragma once

// 错误是可处理的值，不是异常。Error 携带足够的上下文让调用方定位问题：
// 属于哪个领域、什么语义、发生在哪个 stage 和哪一帧、由什么原因引起。
// 展示与本地化由应用负责，这里只保证信息不丢失。

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pano/core/identifiers.hpp"

namespace pano {

// 错误语义。这些取值描述"发生了什么"，不描述"谁报的"——后者是 domain。
// 新增取值意味着调用方可能需要新的处理分支，因此保持克制。
enum class ErrorCode : std::uint16_t {
    // 调用方给出的参数本身非法。
    invalidArgument = 1,
    // 数据结构合法但内容不符合声明的格式或语义。
    invalidFormat,
    // 索引、尺寸或偏移越界。
    outOfBounds,
    // 请求本身合理，但当前实现不提供该能力。
    unsupported,
    // 单项都支持，但这个组合没有合法路径；诊断应列出被排除的候选。
    unsupportedCombination,
    // 目标资源域无法导入源布局，且策略不允许显式传输。
    incompatibleSurface,
    // 资源存在但描述符、generation 或所有权与请求不符。
    resourceMismatch,
    // 预算不足；诊断应给出请求量与实测可用量。
    insufficientMemory,
    // 设备或驱动失效。会话必须终止，资源被隔离而不是回池。
    deviceLost,
    // 队列已满。这是背压信号，不是错误状态——调用方应等待 credit 后重试。
    wouldBlock,
    // 对象尚未进入可用状态。
    notReady,
    // 被取消。
    cancelled,
    // I/O 失败。
    ioError,
    // 不变量被破坏。出现它说明有缺陷，不是可预期的运行时状况。
    internalError,
};

std::string_view describe(ErrorCode code) noexcept;

// 报错方的身份。用可扩展的字符串而不是封闭枚举：插件要能声明自己的域，
// 而核心不应该为了新增一个 provider 就改自己的头文件。
class ErrorDomain {
public:
    constexpr explicit ErrorDomain(std::string_view name) noexcept
        : name_(name) {}

    constexpr std::string_view name() const noexcept { return name_; }

    friend constexpr bool operator==(ErrorDomain a, ErrorDomain b) noexcept {
        return a.name_ == b.name_;
    }

private:
    std::string_view name_;
};

namespace domain {
inline constexpr ErrorDomain core{"pano.core"};
inline constexpr ErrorDomain contracts{"pano.contracts"};
inline constexpr ErrorDomain platform{"pano.platform"};
inline constexpr ErrorDomain runtime{"pano.runtime"};
inline constexpr ErrorDomain kit{"pano.kit"};
}  // namespace domain

// 一条诊断上下文。键是稳定的机器可读标识，值是人类可读的说明。
struct ErrorContext {
    std::string key;
    std::string value;
};

// 失败的完整描述。cause 形成因果链：底层 provider 的原始失败不会在向上
// 传递时被抹掉，只是被包裹。
class Error {
public:
    Error(ErrorDomain domain, ErrorCode code, std::string message)
        : domain_(domain), code_(code), message_(std::move(message)) {}

    ErrorDomain domain() const noexcept { return domain_; }
    ErrorCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }

    // 失败发生在哪个 stage、哪一帧。两者都可能缺失：并非所有失败都发生在
    // 帧处理过程中。
    const std::optional<StageID>& stage() const noexcept { return stage_; }
    const std::optional<FrameID>& frame() const noexcept { return frame_; }
    const std::vector<ErrorContext>& context() const noexcept {
        return context_;
    }
    // 引发本次失败的下层错误。
    const Error* cause() const noexcept { return cause_.get(); }

    Error& at(StageID stage) &;
    Error&& at(StageID stage) &&;
    Error& at(FrameID frame) &;
    Error&& at(FrameID frame) &&;
    Error& with(std::string key, std::string value) &;
    Error&& with(std::string key, std::string value) &&;
    Error& causedBy(Error cause) &;
    Error&& causedBy(Error cause) &&;

    // 单行摘要，供日志使用。不做本地化，也不保证格式稳定。
    std::string describe() const;

private:
    ErrorDomain domain_;
    ErrorCode code_;
    std::string message_;
    std::optional<StageID> stage_;
    std::optional<FrameID> frame_;
    std::vector<ErrorContext> context_;
    std::shared_ptr<const Error> cause_;
};

}  // namespace pano

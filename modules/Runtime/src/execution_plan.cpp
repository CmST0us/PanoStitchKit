#include "pano/runtime/execution_plan.hpp"

#include <sstream>

namespace pano {
namespace {

// 稳定的顺序敏感散列。同一份计划在任何机器上得到同一个指纹。
void mix(std::uint64_t& hash, std::uint64_t value) noexcept {
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
}

void mix(std::uint64_t& hash, std::string_view text) noexcept {
    for (const char character : text) {
        mix(hash, static_cast<std::uint64_t>(static_cast<unsigned char>(
                      character)));
    }
}

}  // namespace

ExecutionPlan::ExecutionPlan(std::vector<PlannedStage> stages,
                             std::vector<PlannedTransfer> transfers,
                             std::uint64_t reservedBytes,
                             bool preferHighCapacityCores)
    : stages_(std::move(stages)),
      transfers_(std::move(transfers)),
      reservedBytes_(reservedBytes),
      preferHighCapacityCores_(preferHighCapacityCores) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const PlannedStage& stage : stages_) {
        mix(hash, stage.stage.value());
        mix(hash, stage.provider);
        mix(hash, stage.capability.name());
        mix(hash, stage.capability.version());
        mix(hash, stage.device.value());
        mix(hash, stage.domain.name());
        if (stage.inputDevice) {
            mix(hash, stage.consumingDevice().value());
            mix(hash, stage.consumingDomain().name());
        }
        // 张数进指纹：同样的描述出一张还是出两张，是两份不同的计划
        // （预算不同、下游拿到的面不同）。
        mix(hash, stage.outputCount);
        mix(hash, stage.output.width);
        mix(hash, stage.output.height);
        mix(hash, static_cast<std::uint64_t>(stage.output.bitsPerSample));
        mix(hash, static_cast<std::uint64_t>(stage.accelerated ? 1 : 0));
    }
    for (const PlannedTransfer& transfer : transfers_) {
        mix(hash, transfer.from.value());
        mix(hash, transfer.to.value());
        mix(hash, static_cast<std::uint64_t>(transfer.kind));
        mix(hash, transfer.bytes);
    }
    mix(hash, reservedBytes_);
    // 策略也进指纹：换了 CPU 偏好就是换了一份计划，"这次跑的还是不是同一套"
    // 必须能答出来。
    mix(hash, static_cast<std::uint64_t>(preferHighCapacityCores_ ? 1 : 0));
    fingerprint_ = hash;
}

std::uint64_t ExecutionPlan::hostTransferBytes() const noexcept {
    std::uint64_t total = 0;
    for (const PlannedTransfer& transfer : transfers_) {
        if (transfer.kind == InteropKind::hostTransfer) total += transfer.bytes;
    }
    return total;
}

std::uint64_t ExecutionPlan::deviceCopyBytes() const noexcept {
    std::uint64_t total = 0;
    for (const PlannedTransfer& transfer : transfers_) {
        if (transfer.kind == InteropKind::deviceCopy) total += transfer.bytes;
    }
    return total;
}

std::string ExecutionPlan::describe() const {
    std::ostringstream out;
    out << "plan fingerprint=" << std::hex << fingerprint_ << std::dec << '\n';
    for (const PlannedStage& stage : stages_) {
        out << "  stage " << stage.stage.value() << ' ' << stage.name << ": "
            << stage.provider << " on device " << stage.device.value() << '/'
            << stage.domain.name() << " -> " << stage.output.describe()
            << (stage.accelerated ? " [accelerated]" : " [software]") << '\n';
    }
    for (const PlannedStage& stage : stages_) {
        if (stage.inputDevice) out << "  stage " << stage.stage.value() << " input device "
            << stage.consumingDevice().value() << '/' << stage.consumingDomain().name() << '\n';
    }
    for (const PlannedTransfer& transfer : transfers_) {
        out << "  edge " << transfer.from.value() << " -> "
            << transfer.to.value() << ": " << pano::describe(transfer.kind);
        if (transfer.bytes != 0) out << ' ' << transfer.bytes << " bytes";
        out << '\n';
    }
    // 三个结论分别报告，不合并成一个 zero-copy 布尔值。
    out << "  reserved=" << reservedBytes_ << " bytes\n"
        << "  hostTransfer=" << hostTransferBytes() << " bytes\n"
        << "  deviceCopy=" << deviceCopyBytes() << " bytes\n"
        << "  performance: not measured by the compiler";
    return out.str();
}

}  // namespace pano

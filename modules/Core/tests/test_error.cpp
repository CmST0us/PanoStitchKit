// 错误的契约：上下文不丢失、因果链可展开、Result 不静默吞掉失败。

#include <iostream>
#include <string>

#include "pano/core/result.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

void testResultCarriesValue() {
    Result<int> ok{42};
    CHECK(ok.hasValue());
    CHECK(static_cast<bool>(ok));
    CHECK(ok.value() == 42);
    CHECK(ok.valueOr(0) == 42);
}

void testResultCarriesError() {
    Result<int> failed{makeError(domain::core, ErrorCode::unsupported, "nope")};
    CHECK(!failed.hasValue());
    CHECK(!static_cast<bool>(failed));
    CHECK(failed.error().code() == ErrorCode::unsupported);
    CHECK(failed.error().domain() == domain::core);
    CHECK(failed.valueOr(7) == 7);
}

void testVoidResult() {
    Status ok = success();
    CHECK(ok.hasValue());
    Status failed{makeError(domain::runtime, ErrorCode::cancelled, "stopped")};
    CHECK(!failed.hasValue());
    CHECK(failed.error().code() == ErrorCode::cancelled);
}

void testContextIsPreserved() {
    const FrameID frame{ClipID{1}, Epoch{1}, 17};
    Error error = makeError(domain::platform, ErrorCode::incompatibleSurface,
                            "目标资源域无法导入源布局")
                      .at(StageID{4})
                      .at(frame)
                      .with("sourceDomain", "dmabuf")
                      .with("targetDomain", "cuda");

    CHECK(error.stage().has_value());
    CHECK(error.stage()->value() == 4);
    CHECK(error.frame().has_value());
    CHECK(error.frame()->sequence == 17);
    CHECK(error.context().size() == 2);
    CHECK(error.context()[0].key == "sourceDomain");

    const std::string described = error.describe();
    CHECK(described.find("incompatibleSurface") != std::string::npos);
    CHECK(described.find("dmabuf") != std::string::npos);
    CHECK(described.find("stage=4") != std::string::npos);
}

void testCauseChain() {
    // 底层 provider 的原始失败在向上传递时被包裹，而不是被抹掉。
    Error driver = makeError(domain::platform, ErrorCode::deviceLost,
                             "command buffer 失败");
    Error stage = makeError(domain::runtime, ErrorCode::internalError,
                            "渲染阶段未完成")
                      .causedBy(std::move(driver));
    Error session = makeError(domain::kit, ErrorCode::ioError, "导出终止")
                        .causedBy(std::move(stage));

    CHECK(session.cause() != nullptr);
    CHECK(session.cause()->code() == ErrorCode::internalError);
    CHECK(session.cause()->cause() != nullptr);
    CHECK(session.cause()->cause()->code() == ErrorCode::deviceLost);

    const std::string described = session.describe();
    CHECK(described.find("deviceLost") != std::string::npos);
    CHECK(described.find("caused by") != std::string::npos);
}

void testMoveOnlyValue() {
    // Result 必须能承载不可复制的类型：设备资源租约就是这样的。
    Result<std::unique_ptr<int>> owned{std::make_unique<int>(5)};
    CHECK(owned.hasValue());
    auto taken = std::move(owned).value();
    CHECK(taken != nullptr && *taken == 5);
}

void testDomainsAreDistinct() {
    CHECK(!(domain::core == domain::runtime));
    CHECK(domain::core == ErrorDomain{"pano.core"});
}

}  // namespace

int main() {
    testResultCarriesValue();
    testResultCarriesError();
    testVoidResult();
    testContextIsPreserved();
    testCauseChain();
    testMoveOnlyValue();
    testDomainsAreDistinct();

    if (failures != 0) {
        std::cerr << failures << " error assertion(s) failed\n";
        return 1;
    }
    std::cout << "error and Result contracts passed\n";
    return 0;
}

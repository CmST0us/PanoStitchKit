#include "panostitchkit/oq101_main10_stitcher.hpp"

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testOrdinaryInferenceSelection() {
    using namespace panostitchkit;
    DjiOq101Main10Stitcher stitcher;DjiOq101Main10StitcherOptions options;
    require(options.ordinary_inference_backend==DjiAiInferenceBackend::platform_default,"Default inference backend changed");
    options.ordinary_inference_backend=static_cast<DjiAiInferenceBackend>(99);
    auto status=stitcher.initialize({},options);
    require(!status && status.code==ErrorCode::invalid_argument && status.message.find("inference backend")!=std::string::npos,"Invalid inference backend accepted");
    options.ordinary_inference_backend=DjiAiInferenceBackend::opengl_es;
    for(auto backend:{DjiOq101Main10AiBackend::mnn,DjiOq101Main10AiBackend::studio}){
        options.ai_backend=backend;stitcher.reset();status=stitcher.initialize({},options);
        require(!status && status.code==ErrorCode::unsupported && status.message.find("ordinary source")!=std::string::npos,"GLES ignored on private AI route");
    }
    options.ai_backend=DjiOq101Main10AiBackend::source;options.high_precision=true;
    stitcher.reset();status=stitcher.initialize({},options);
    require(!status && status.code==ErrorCode::unsupported && status.message.find("ordinary source")!=std::string::npos,"GLES ignored on high precision route");
    options.high_precision=false;options.input_width=options.input_height=3840;
    stitcher.reset();status=stitcher.initialize({},options);
    require(!status && status.message.find("resource_root")!=std::string::npos,"Valid GLES option did not reach ordinary resource validation");
    for(auto backend:{DjiAiInferenceBackend::rknn_fp16,DjiAiInferenceBackend::rknn_int8}){
        options.ordinary_inference_backend=backend;stitcher.reset();status=stitcher.initialize({},options);
        require(!status && status.code==ErrorCode::invalid_argument && status.message.find("ordinary_rknn_model")!=std::string::npos,
                "RKNN precision selection ignored a missing model");
        options.high_precision=true;stitcher.reset();status=stitcher.initialize({},options);
        require(!status && status.code==ErrorCode::unsupported,"RKNN selected for high precision pipeline");
        options.high_precision=false;
    }
}

void testHighPrecisionBackendSelection() {
    using namespace panostitchkit;
    require(!DjiOq101Main10StitcherOptions{}.high_precision, "Ordinary default changed");
    for (auto backend : {DjiOq101Main10AiBackend::mnn, DjiOq101Main10AiBackend::studio}) {
        DjiOq101Main10Stitcher stitcher;
        DjiOq101Main10StitcherOptions options;
        options.high_precision = true; options.ai_backend = backend;
        auto status = stitcher.initialize({}, options);
        require(!status && status.code == ErrorCode::unsupported &&
                status.message.find("source backend") != std::string::npos,
                "HighPrecision selected a private backend");
    }
}

void testSourceResourceValidation() {
    using namespace panostitchkit;
    DjiOq101Main10Stitcher stitcher;DjiOq101Main10StitcherOptions options;
    options.input_width=3840;options.input_height=3840;options.dji_studio_application.clear();
    auto status=stitcher.initialize({},options);
    require(!status&&status.message.find("resource_root")!=std::string::npos,"Source backend must require explicit resources without requiring Studio app");
    stitcher.reset();options.resource_root="/nonexistent/1.2.11";status=stitcher.initialize({},options);
    require(!status&&status.message.find("应用包")==std::string::npos,"Source backend required private application path");
}

void testDefaultsAndUninitializedState() {
    const panostitchkit::DjiOq101Main10StitcherOptions options;
    require(options.ai_backend ==
                panostitchkit::DjiOq101Main10AiBackend::source,
            "默认 AI backend 必须是无需私有运行时的 source");
    require(options.compute_backend ==
                panostitchkit::DjiOq101Main10ComputeBackend::metal,
            "默认 compute backend 必须是 metal");

    panostitchkit::DjiOq101Main10Stitcher stitcher;
    require(stitcher.state() ==
                panostitchkit::DjiOq101Main10StitcherState::uninitialized,
            "新实例必须是 uninitialized");
    require(stitcher.nextFrameIndex() == 0U &&
                stitcher.metadataFrameCount() == 0U &&
                stitcher.rollingMeshChangedCount() == 0U &&
                stitcher.globalMatrixChangedCount() == 0U,
            "新实例的帧状态必须为空");
    require(!stitcher.processFrame(0U, {}, {}),
            "未初始化实例必须拒绝 processFrame");
    require(!stitcher.processGpuFrame(0U, {}, {}),
            "未初始化实例必须拒绝 processGpuFrame");
    require(stitcher.state() ==
                panostitchkit::DjiOq101Main10StitcherState::uninitialized,
            "未初始化 CPU/GPU 调用不能伪造 execution_failed");

    const panostitchkit::DjiOq101Main10FrameDiagnostics diagnostics;
    require(!diagnostics.gpu_native_input_output &&
                diagnostics.original_rgba16float_upload_count == 0U &&
                diagnostics.final_rgba16float_readback_count == 0U &&
                diagnostics.pano_bgra8_readback_count == 0U &&
                diagnostics.cylinder_seam_bgra8_upload_count == 0U,
            "默认 transfer diagnostics 必须是 CPU/零计数");
}

void testConfigurationFailuresDoNotLoadPrivateRuntime() {
    panostitchkit::DjiVideoMetadata metadata;
    panostitchkit::DjiOq101Main10Stitcher stitcher;

    panostitchkit::DjiOq101Main10StitcherOptions options;
    const auto empty_size = stitcher.initialize(metadata, options);
    require(!empty_size &&
                empty_size.code == panostitchkit::ErrorCode::invalid_argument,
            "空输入尺寸必须在访问私有 runtime 前失败");
    require(stitcher.state() == panostitchkit::
                DjiOq101Main10StitcherState::initialization_failed,
            "配置失败必须进入 initialization_failed");
    require(!stitcher.processFrame(0U, {}, {}),
            "初始化失败后必须拒绝 processFrame");
    require(!stitcher.processGpuFrame(0U, {}, {}),
            "初始化失败后必须拒绝 processGpuFrame");
    require(stitcher.state() == panostitchkit::
                DjiOq101Main10StitcherState::initialization_failed,
            "初始化失败状态不能被 processFrame 改写");

    const auto retry_without_reset = stitcher.initialize(metadata, options);
    require(!retry_without_reset,
            "初始化失败后不 reset 不能直接重试");
    stitcher.reset();
    require(stitcher.state() ==
                panostitchkit::DjiOq101Main10StitcherState::uninitialized,
            "reset 必须恢复 uninitialized");

    options.input_width = 4U;
    options.input_height = 4U;
    options.output_width = 8U;
    options.output_height = 0U;
    const auto partial_output = stitcher.initialize(metadata, options);
    require(!partial_output &&
                partial_output.message.find("同时") != std::string::npos,
            "只给一个输出维度必须失败");

    stitcher.reset();
    options.output_width = 0U;
    options.output_height = 0U;
    options.ai_backend =
        static_cast<panostitchkit::DjiOq101Main10AiBackend>(99);
    const auto invalid_ai = stitcher.initialize(metadata, options);
    require(!invalid_ai &&
                invalid_ai.message.find("backend") != std::string::npos,
            "非法 AI backend 枚举必须失败");

    stitcher.reset();
    options.ai_backend = panostitchkit::DjiOq101Main10AiBackend::mnn;
    options.compute_backend =
        static_cast<panostitchkit::DjiOq101Main10ComputeBackend>(99);
    const auto invalid_compute = stitcher.initialize(metadata, options);
    require(!invalid_compute &&
                invalid_compute.message.find("backend") != std::string::npos,
            "非法 compute backend 枚举必须失败");
}

void testMetadataFailurePrecedesResourceResolution() {
    panostitchkit::DjiOq101Main10StitcherOptions options;
    options.input_width = 4U;
    options.input_height = 4U;
    options.resource_root = "/绝对不存在/不应被访问";

    panostitchkit::DjiVideoMetadata metadata;
    metadata.product_schema = "not-oq101";
    metadata.product_name = "not-osmo360";

    panostitchkit::DjiOq101Main10Stitcher stitcher;
    const auto status = stitcher.initialize(metadata, options);
    require(!status && status.code == panostitchkit::ErrorCode::unsupported,
            "错误产品必须在资源解析前以 unsupported 失败，实际诊断=" +
                status.message);
    require(status.message.find("oq101") != std::string::npos,
            "错误产品诊断必须指出 oq101 契约");

    stitcher.reset();
    metadata.product_schema = "oq101";
    metadata.product_name = "Osmo 360";
    const auto incomplete = stitcher.initialize(metadata, options);
    require(!incomplete &&
                incomplete.code == panostitchkit::ErrorCode::invalid_format,
            "缺失 EIS 字段必须在资源解析前失败");
}

void testMoveKeepsObjectsResettable() {
    panostitchkit::DjiOq101Main10Stitcher source;
    panostitchkit::DjiOq101Main10Stitcher destination(std::move(source));
    require(destination.state() == panostitchkit::
                DjiOq101Main10StitcherState::uninitialized,
            "移动后的目标状态错误");
    require(source.state() == panostitchkit::
                DjiOq101Main10StitcherState::uninitialized,
            "已移出实例的查询必须安全");
    source.reset();
    destination.reset();
    require(!source.processGpuFrame(0U, {}, {}),
            "已移出实例 reset 后必须安全拒绝 GPU frame");

    panostitchkit::DjiOq101Main10StitcherOptions options;
    panostitchkit::DjiVideoMetadata metadata;
    require(!source.initialize(metadata, options),
            "已移出实例必须能重新建立 PIMPL 并报告配置失败");
    require(source.state() == panostitchkit::
                DjiOq101Main10StitcherState::initialization_failed,
            "已移出实例重新使用后的状态错误");
}

}  // 命名空间

int main() {
    try {
        testOrdinaryInferenceSelection();
        testHighPrecisionBackendSelection();
        testSourceResourceValidation();
        testDefaultsAndUninitializedState();
        testConfigurationFailuresDoNotLoadPrivateRuntime();
        testMetadataFailurePrecedesResourceResolution();
        testMoveKeepsObjectsResettable();
        std::cout << "OQ101 Main10 Stitcher 状态测试通过\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "OQ101 Main10 Stitcher 状态测试失败: "
                  << exception.what() << '\n';
        return 1;
    }
}

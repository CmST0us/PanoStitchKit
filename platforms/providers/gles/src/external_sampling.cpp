#include "pano/platforms/gles/external_sampling.hpp"

#include <cstring>
#include <string>

namespace pano::platforms::gles {
namespace {

using interop::dmabuf::Image;
using interop::dmabuf::PixelFormat;

Status rewriteOne(std::string& source, const std::string& name) {
    // 顺序：先换采样调用，再换声明。
    //
    // 这里有一个自我递归的隐患——声明替换插进去的辅助函数体里也有一个
    // `texture(<name>, …)`，如果它还能匹配调用的锚点，就会被改成
    // `sample_<name>(<name>, …)`，着色器里出现无限递归。
    //
    // **实测过：当前挡住它的其实不是顺序，而是空格。** 锚点是 `texture(<name>, `
    // ——逗号后带一个空格；辅助函数体发出的是 `texture(<name>,…)`——不带空格。
    // 两者不可能匹配，所以把顺序颠倒过来也不会递归（变异验证：0 处失败）。
    // 只有在顺序颠倒**且**辅助函数体带空格时才真的递归（变异验证：3 处失败）。
    //
    // 顺序仍然保持这样，因为它是**不依赖格式**的那道防线：有人把辅助函数体重新
    // 排版加上空格，隐患就回来了。对照用例钉的是结果——辅助函数体里必须仍是
    // `texture(`，不是 `sample_`——所以无论隐患从哪条路径出现都会被抓到。
    const std::string sample = "texture(" + name + ", ";
    const std::string call = "sample_" + name + "(";
    auto at = source.find(sample);
    if (at == std::string::npos) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "外部改写找不到 " + name + " 的采样调用锚点");
    }
    while (at != std::string::npos) {
        source.replace(at, sample.size(), call);
        at = source.find(sample, at + call.size());
    }

    const std::string declaration = "uniform highp sampler2D " + name + ";";
    at = source.find(declaration);
    if (at == std::string::npos) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "外部改写找不到 " + name + " 的采样器声明锚点");
    }
    // 钳位在**可见坐标系**里做，再加裁剪原点换算到存储坐标系。线性分支保持原样
    // ——它的 EGL 图像本来就是可见尺寸。
    source.replace(
        at, declaration.size(),
        "uniform highp samplerExternalOES " + name + ";\n"
        "uniform vec4 " + name + "_visible;\n"
        "uniform vec2 " + name + "_storage;\n"
        "vec4 sample_" + name + "(vec2 uv){\n"
        "    if(" + name + "_storage.x==0.0)return texture(" + name + ",uv);\n"
        "    vec2 p=clamp(uv*" + name + "_visible.xy,vec2(0.5)," + name +
            "_visible.xy-0.5);\n"
        "    return texture(" + name + ",(p+" + name + "_visible.zw)/" + name +
            "_storage);\n}");
    return success();
}

}  // namespace

Result<std::string> externalSamplingSource(std::string source) {
    for (const char* name : {kMasterSamplerName, kSlaveSamplerName}) {
        if (Status done = rewriteOne(source, name); !done) {
            return std::move(done).error();
        }
    }
    // 扩展指令要在 `#version` 之后。源码里已经有就不重复插——重复的 #extension
    // 是合法的，但会让"这段源码从哪来"变得难说清。
    constexpr const char* kDirective =
        "#extension GL_OES_EGL_image_external_essl3 : require\n";
    if (source.find("GL_OES_EGL_image_external_essl3") == std::string::npos) {
        const auto firstLine = source.find('\n');
        if (firstLine == std::string::npos) {
            return makeError(domain::platform, ErrorCode::invalidFormat,
                             "外部改写需要源码带 #version 行");
        }
        source.insert(firstLine + 1U, kDirective);
    }
    return source;
}

bool externalSamplingSupported(const GlApi& api) {
    const GlUbyte* extensions = api.glGetString(kGlExtensions);
    return extensions != nullptr &&
           std::strstr(reinterpret_cast<const char*>(extensions),
                       "GL_OES_EGL_image_external_essl3") != nullptr;
}

Status bindExternalSampling(const GlApi& api, GlUint program, const char* name,
                            const Image& image) {
    if (name == nullptr || program == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "外部采样绑定需要非零 program 与采样器名");
    }
    if (Status valid = image.validate(); !valid) return valid;
    const std::string base = name;
    const bool afbc = image.format == PixelFormat::afbcYuv420_10bit;
    api.glUseProgram(program);
    api.glUniform4f(api.glGetUniformLocation(program, (base + "_visible").c_str()),
                    float(image.width), float(image.height), float(image.cropLeft),
                    float(image.cropTop));
    // 线性布局写 (0, 0)：它同时是"走线性分支"的标记，不是"尺寸未知"。
    api.glUniform2f(api.glGetUniformLocation(program, (base + "_storage").c_str()),
                    afbc ? float(image.storageWidth) : 0.0F,
                    afbc ? float(image.storageHeight) : 0.0F);
    return checkGlError(api, "绑定外部采样的裁剪与存储尺寸");
}

}  // namespace pano::platforms::gles

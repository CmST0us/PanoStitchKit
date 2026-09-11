// 外部采样改写的契约测试。
//
// 这段改写是**字符串变换**，所以能在任何机器上逐字验证——不需要 GPU。它值得逐字
// 验证：改写少动一处，DMA-BUF 路径与 host 路径会给出不同的画面，**而且不报错**。
//
// 最要命的一条是辅助函数体的**自我递归**：插进去的函数体里也有一个
// `texture(<name>, …)`，它要是还能匹配调用的锚点，就会被改成
// `sample_<name>(<name>, …)`，着色器里出现无限递归。
//
// 实测过这个隐患的真实成因：当前挡住它的是**空格**（锚点逗号后带空格，函数体不带），
// 不是替换顺序——顺序颠倒但保持无空格时零处失败，顺序颠倒**且**函数体带空格才
// 真的递归。所以下面钉的是**结果**而不是某一种写法：函数体里必须仍是 `texture(`。
// 这样无论隐患从哪条路径出现都会被抓到。

#include <cstdio>
#include <string>

#include "pano/platforms/gles/external_sampling.hpp"

namespace {

using namespace pano::platforms::gles;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

std::size_t count(const std::string& text, const std::string& needle) {
    std::size_t found = 0;
    for (std::size_t at = text.find(needle); at != std::string::npos;
         at = text.find(needle, at + needle.size())) {
        ++found;
    }
    return found;
}

const std::string kBase =
    "#version 310 es\n"
    "precision highp float;\n"
    "uniform highp sampler2D master_texture;\n"
    "uniform highp sampler2D slave_texture;\n"
    "in vec2 vUv;\n"
    "out vec4 color;\n"
    "void main() {\n"
    "    vec4 a = texture(master_texture, vUv);\n"
    "    vec4 b = texture(slave_texture, vUv);\n"
    "    vec4 c = texture(master_texture, vUv + vec2(0.5));\n"
    "    color = a + b + c;\n"
    "}\n";

}  // namespace

int main() {
    std::printf("外部采样的源码改写\n");

    auto rewritten = externalSamplingSource(kBase);
    check(static_cast<bool>(rewritten), "基础源码改写成功");
    if (!rewritten) {
        std::printf("    %s\n", std::move(rewritten).error().message().c_str());
        return 1;
    }
    const std::string& out = rewritten.value();

    // 两个采样器都换成了外部采样器，且没有残留 sampler2D。
    check(contains(out, "uniform highp samplerExternalOES master_texture;") &&
              contains(out, "uniform highp samplerExternalOES slave_texture;"),
          "两个采样器都改成了 samplerExternalOES");
    check(!contains(out, "sampler2D"), "没有残留的 sampler2D 声明");

    // 三处采样调用全部改写——只改第一处也不会报错，但画面会错。
    check(count(out, "sample_master_texture(") == 3U,
          "master 的两处调用与一处辅助函数定义都在（共三处）");
    check(count(out, "sample_slave_texture(") == 2U,
          "slave 的一处调用与一处辅助函数定义都在（共两处）");
    check(!contains(out, "texture(master_texture, vUv)"),
          "原始的 master 采样调用没有残留");

    // **替换顺序**：辅助函数体里必须仍是 texture(...)，不能被改成 sample_...。
    check(contains(out, "return texture(master_texture,uv);") &&
              contains(out, "return texture(slave_texture,uv);"),
          "辅助函数体里的线性分支仍是 texture()，没有被改成自我递归");
    check(!contains(out, "sample_master_texture(master_texture,"),
          "没有出现 sample_master_texture(master_texture, …) 这种递归");

    // 两个 uniform 都加上了。
    check(contains(out, "uniform vec4 master_texture_visible;") &&
              contains(out, "uniform vec2 master_texture_storage;") &&
              contains(out, "uniform vec4 slave_texture_visible;") &&
              contains(out, "uniform vec2 slave_texture_storage;"),
          "每个采样器都加了 _visible 与 _storage 两个 uniform");

    // AFBC 分支：**钳位必须在加裁剪原点之前**。顺序反了，补齐区会进入滤波。
    const std::size_t clampAt = out.find("clamp(uv*master_texture_visible.xy");
    const std::size_t cropAt = out.find("(p+master_texture_visible.zw)");
    check(clampAt != std::string::npos && cropAt != std::string::npos &&
              clampAt < cropAt,
          "钳位发生在可见坐标系里，且在加裁剪原点之前");
    check(contains(out, "vec2(0.5),master_texture_visible.xy-0.5"),
          "钳到的是像素中心 [0.5, 尺寸-0.5]，不是 [0, 尺寸]");
    check(contains(out, "if(master_texture_storage.x==0.0)"),
          "线性布局按 storage.x == 0 走另一条分支");

    // 扩展指令由改写插入，位置在 #version 之后，且只插一次。
    const std::size_t versionAt = out.find("#version 310 es");
    const std::size_t directiveAt =
        out.find("#extension GL_OES_EGL_image_external_essl3 : require");
    check(versionAt != std::string::npos && directiveAt != std::string::npos &&
              versionAt < directiveAt,
          "扩展指令插在 #version 之后");
    check(count(out, "#extension GL_OES_EGL_image_external_essl3") == 1U,
          "扩展指令只插了一次");
    {
        // 源码自己带了指令时不重复插。
        std::string already = kBase;
        already.insert(already.find('\n') + 1U,
                       "#extension GL_OES_EGL_image_external_essl3 : require\n");
        auto twice = externalSamplingSource(already);
        check(twice && count(twice.value(),
                             "#extension GL_OES_EGL_image_external_essl3") == 1U,
              "源码自带指令时不重复插入");
    }

    // 幂等性：改写过的源码再改一次必须失败（锚点已经没了），而不是悄悄改第二遍。
    check(!externalSamplingSource(out), "对已改写的源码再改一次会失败");

    std::printf("\n拒绝路径\n");
    {
        std::string missingCall = kBase;
        const std::string sample = "texture(master_texture, ";
        for (auto at = missingCall.find(sample); at != std::string::npos;
             at = missingCall.find(sample)) {
            missingCall.replace(at, sample.size(), "vec4(0.0) * float(");
        }
        check(!externalSamplingSource(missingCall), "缺少采样调用锚点被拒绝");
    }
    {
        std::string missingDeclaration = kBase;
        const std::string declaration = "uniform highp sampler2D slave_texture;";
        missingDeclaration.replace(missingDeclaration.find(declaration),
                                   declaration.size(),
                                   "uniform lowp sampler2D slave_texture;");
        check(!externalSamplingSource(missingDeclaration),
              "采样器声明的精度限定不匹配时被拒绝（锚点是逐字的）");
    }
    check(!externalSamplingSource(""), "空源码被拒绝");
    check(!externalSamplingSource("uniform highp sampler2D master_texture;"),
          "只有声明没有调用被拒绝");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}

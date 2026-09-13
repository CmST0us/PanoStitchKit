// 链清单的解析。**到处都编**，不只在有 librknnrt 的平台。
//
// 它是纯文本处理，没有一行碰厂商的 API，而它是 `RknnTensorChain` 唯一容易写错的
// 部分（清单少一行的后果是少跑一段或少做一次排列，而那不会报错）。放在这里就能在
// macOS 上有一条每次 CI 都走的用例——板子上跑的那一份与它是同一份代码。

#include "pano/platforms/rockchip/rknn_tensor_session.hpp"

#include <sstream>
#include <utility>

namespace pano::platforms::rockchip {

Result<RknnChainManifest> parseChainManifest(const std::string& text) {
    RknnChainManifest manifest;
    std::istringstream stream(text);
    std::string line;
    std::size_t number = 0;
    while (std::getline(stream, line)) {
        ++number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        std::istringstream fields(line);
        std::string keyword;
        fields >> keyword;
        if (keyword == "segment") {
            std::string file;
            if (!(fields >> file)) {
                return makeError(domain::platform, ErrorCode::invalidFormat,
                                 "清单第 " + std::to_string(number) +
                                     " 行：segment 后面要有文件名");
            }
            manifest.segments.push_back(file);
            continue;
        }
        if (keyword == "permute") {
            RknnRowPermutation rule;
            std::size_t rows = 0;
            std::size_t stride = 0;
            if (!(fields >> rule.source >> rule.result >> rows >> stride)) {
                return makeError(domain::platform, ErrorCode::invalidFormat,
                                 "清单第 " + std::to_string(number) +
                                     " 行：permute 要有 源 结果 行数 每行元素数");
            }
            rule.rows = rows;
            rule.stride = stride;
            std::size_t start = 0;
            std::size_t count = 0;
            std::size_t covered = 0;
            while (fields >> start >> count) {
                if (count == 0U || start + count > rows) {
                    return makeError(domain::platform, ErrorCode::invalidFormat,
                                     "清单第 " + std::to_string(number) +
                                         " 行：块越界");
                }
                rule.blocks.emplace_back(start, count);
                covered += count;
            }
            // **覆盖必须正好是全部行**：少一块的后果是结果里留着上一帧的行，
            // 而那不会报错。
            if (rule.blocks.empty() || covered != rows) {
                return makeError(domain::platform, ErrorCode::invalidFormat,
                                 "清单第 " + std::to_string(number) +
                                     " 行：块加起来必须正好是 " +
                                     std::to_string(rows) + " 行");
            }
            manifest.permutations.push_back(std::move(rule));
            continue;
        }
        if (keyword == "attention") {
            RknnHostAttention rule;
            std::size_t rows = 0;
            std::size_t channels = 0;
            std::size_t components = 0;
            double scale = 0.0;
            if (!(fields >> rule.left >> rule.right >> rule.result >> rows >>
                  channels >> components >> scale >> rule.valueFile >>
                  rule.gridFile)) {
                return makeError(domain::platform, ErrorCode::invalidFormat,
                                 "清单第 " + std::to_string(number) +
                                     " 行：attention 要有 左 右 结果 行数 通道数 "
                                     "分量数 scale value 文件 grid 文件");
            }
            if (rows == 0U || channels == 0U || components == 0U) {
                return makeError(domain::platform, ErrorCode::invalidFormat,
                                 "清单第 " + std::to_string(number) +
                                     " 行：行数/通道数/分量数都必须非零");
            }
            rule.rows = rows;
            rule.channels = channels;
            rule.components = components;
            rule.scale = static_cast<float>(scale);
            manifest.attentions.push_back(std::move(rule));
            continue;
        }
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "清单第 " + std::to_string(number) + " 行不认识：" + line);
    }
    if (manifest.segments.empty()) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "清单里一段都没有");
    }
    return manifest;
}


}  // namespace pano::platforms::rockchip

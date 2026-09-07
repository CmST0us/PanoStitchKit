#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>
namespace panostitchkit::internal {
inline std::string modelTreeDigest(const std::filesystem::path &root) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    if (!fs::is_directory(root) || fs::is_symlink(root))
        return {};
    for (const auto &entry : fs::recursive_directory_iterator(root)) {
        if (entry.is_symlink())
            return {};
        if (entry.is_regular_file())
            files.push_back(entry.path().lexically_relative(root));
    }
    if (files.empty())
        return {};
    std::sort(files.begin(), files.end());
    std::string manifest;
    auto digest = [](const void *data, std::size_t length) {
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(data, static_cast<CC_LONG>(length), hash);
        std::ostringstream out;
        for (auto b : hash)
            out << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
        return out.str();
    };
    for (const auto &path : files) {
        std::ifstream input(root / path, std::ios::binary | std::ios::ate);
        if (!input)
            return {};
        auto length = input.tellg();
        if (length < 0 || length > 64 * 1024 * 1024)
            return {};
        std::vector<char> bytes(static_cast<std::size_t>(length));
        input.seekg(0);
        if (length && !input.read(bytes.data(), length))
            return {};
        manifest += path.generic_string();
        manifest += '\0';
        manifest += digest(bytes.data(), bytes.size());
    }
    return digest(manifest.data(), manifest.size());
}
// Call only after source fingerprints/decoding have succeeded. Cache contents
// are verified before reuse; cache failure never prevents loading fresh scratch.
inline std::filesystem::path cacheVerifiedModel(const std::filesystem::path &decoded) {
    namespace fs = std::filesystem;
    try {
        const auto hash = modelTreeDigest(decoded);
        if (hash.empty())
            return decoded;
        auto cached = fs::temp_directory_path() / ("panostitchkit-model-" + hash + ".mlmodelc");
        if (fs::exists(cached))
            return modelTreeDigest(cached) == hash ? cached : decoded;
        std::error_code error;
        fs::rename(decoded, cached, error);
        if (!error)
            return cached;
    } catch (const fs::filesystem_error &) {
    }
    return decoded;
}
} // namespace panostitchkit::internal

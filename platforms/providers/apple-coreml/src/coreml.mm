#include "pano/platforms/apple/coreml.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <CommonCrypto/CommonDigest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <system_error>

#include "pano/core/half.hpp"
#include <utility>

namespace pano::platforms::apple {
namespace {

namespace fs = std::filesystem;

// 单个资源文件的上限。没有上限的话一个被换成几百 MB 的文件会让进程在读取时就
// OOM，而那看起来像是"模型太大"而不是"文件不对"。
constexpr std::streamoff kMaxResourceBytes = 64LL * 1024LL * 1024LL;

Error failure(std::string message, NSError* detail = nil) {
    if (detail != nil) {
        message += std::string{": "} + detail.localizedDescription.UTF8String;
    }
    return makeError(domain::platform, ErrorCode::invalidFormat,
                     std::move(message));
}

std::string hexDigest(const void* data, std::size_t length) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, static_cast<CC_LONG>(length), digest);
    std::ostringstream text;
    for (unsigned char byte : digest) {
        text << std::hex << std::setfill('0') << std::setw(2)
             << static_cast<unsigned>(byte);
    }
    return text.str();
}

// 读一个资源文件并核对指纹。**先验证再解码**：一个被换掉的文件在进解码器之前
// 就被拦住，而不是让解码器去处理它不认识的字节。
Result<std::vector<std::uint8_t>> readVerified(
    const fs::path& path, const std::string& expected,
    const CoreMlResourceDecoder& decoder) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "读不到模型资源：" + path.string());
    }
    const std::streamoff length = stream.tellg();
    if (length <= 0 || length > kMaxResourceBytes) {
        return failure("模型资源的大小不合理：" + path.string());
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), length)) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "模型资源没有被完整读出：" + path.string());
    }
    if (hexDigest(bytes.data(), bytes.size()) != expected) {
        return failure("模型资源的指纹不认识：" + path.string());
    }
    return decoder(bytes);
}

// 一棵已解出来的模型目录的内容指纹。
//
// 它是缓存键：同一份内容不必每次进程启动都重新解一遍。**符号链接一律拒绝**
// ——缓存目录在 /tmp 下，一个指向别处的链接会让"内容指纹"描述的不是这棵树。
std::string treeDigest(const fs::path& root) {
    std::error_code ec;
    if (!fs::is_directory(root, ec) || fs::is_symlink(root, ec)) return {};
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
        if (ec) return {};
        if (entry.is_symlink()) return {};
        if (entry.is_regular_file()) {
            files.push_back(entry.path().lexically_relative(root));
        }
    }
    if (files.empty()) return {};
    std::sort(files.begin(), files.end());
    std::string manifest;
    for (const fs::path& path : files) {
        std::ifstream input(root / path, std::ios::binary | std::ios::ate);
        if (!input) return {};
        const std::streamoff length = input.tellg();
        if (length < 0 || length > kMaxResourceBytes) return {};
        std::vector<char> bytes(static_cast<std::size_t>(length));
        input.seekg(0);
        if (length != 0 && !input.read(bytes.data(), length)) return {};
        manifest += path.generic_string();
        manifest += '\0';
        manifest += hexDigest(bytes.data(), bytes.size());
    }
    return hexDigest(manifest.data(), manifest.size());
}

// 把解出来的树搬进按内容指纹命名的缓存位置。
//
// **缓存失败绝不妨碍加载**：拿不到缓存就用刚解出来的那一份。缓存里已经有一份
// 但内容指纹对不上时同样不用它——那说明有人动过缓存目录。
fs::path cacheVerified(const fs::path& decoded) {
    try {
        const std::string digest = treeDigest(decoded);
        if (digest.empty()) return decoded;
        const fs::path cached =
            fs::temp_directory_path() / ("panostitchkit-coreml-" + digest);
        if (fs::exists(cached)) {
            return treeDigest(cached) == digest ? cached : decoded;
        }
        std::error_code ec;
        fs::rename(decoded, cached, ec);
        if (!ec) return cached;
    } catch (const fs::filesystem_error&) {
        // 落回未缓存的那一份。
    }
    return decoded;
}

NSArray<NSNumber*>* shapeArray(const std::vector<std::size_t>& shape) {
    NSMutableArray<NSNumber*>* result = [NSMutableArray array];
    for (std::size_t size : shape) [result addObject:@(size)];
    return result;
}

// 密集行主序的跨度。三个模型原先各自写死或各自推导，而它们算出来的是同一组数。
NSArray<NSNumber*>* denseStrides(const std::vector<std::size_t>& shape) {
    NSMutableArray<NSNumber*>* result = [NSMutableArray array];
    std::size_t stride = 1;
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
        [result insertObject:@(stride) atIndex:0];
        stride *= *it;
    }
    return result;
}

MLMultiArrayDataType coreMlType(CoreMlDataType type) {
    return type == CoreMlDataType::float16 ? MLMultiArrayDataTypeFloat16
                                           : MLMultiArrayDataTypeFloat32;
}

bool descriptionsMatch(
    NSDictionary<NSString*, MLFeatureDescription*>* descriptions,
    const std::vector<CoreMlTensor>& expected) {
    if (descriptions.count != expected.size()) return false;
    for (const CoreMlTensor& tensor : expected) {
        MLFeatureDescription* description =
            descriptions[@(tensor.name.c_str())];
        if (description == nil ||
            description.type != MLFeatureTypeMultiArray ||
            description.multiArrayConstraint.dataType !=
                coreMlType(tensor.type) ||
            ![description.multiArrayConstraint.shape
                isEqualToArray:shapeArray(tensor.shape)]) {
            return false;
        }
    }
    return true;
}

}  // namespace

// ARC 管着 `model`，所以这里不写 retain/release。scratch 目录仍要手动删：
// 那是文件系统，不是 ObjC 对象。
struct CoreMlModel::State {
    MLModel* model = nil;
    fs::path scratch;
    std::vector<CoreMlTensor> inputs;
    std::vector<CoreMlTensor> outputs;
    mutable std::size_t predictions = 0;

    ~State() {
        std::error_code ignored;
        if (!scratch.empty()) fs::remove_all(scratch, ignored);
    }
};

bool coreMlAvailable() noexcept {
    if (@available(macOS 13.0, *)) {
        return true;
    }
    return false;
}

Result<std::unique_ptr<CoreMlModel>> CoreMlModel::open(
    const CoreMlModelRequest& request,
    const CoreMlResourceDecoder& decoder) {
    if (request.directory.empty() ||
        !fs::path(request.directory).is_absolute()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "模型目录必须是绝对路径");
    }
    if (request.packageName.empty() || request.resources.empty() ||
        request.inputs.empty() || request.outputs.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "模型请求缺少包名、资源列表或张量契约");
    }
    if (decoder == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "资源解码器必须由调用方给出");
    }
    const int units = static_cast<int>(request.units);
    if (units < 0 || units > 3) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "计算单元策略不合法");
    }
    if (!coreMlAvailable()) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Core ML 需要 macOS 13 或更新的系统");
    }

    @autoreleasepool {
        try {
            auto state = std::make_unique<State>();
            state->inputs = request.inputs;
            state->outputs = request.outputs;

            std::string pattern =
                (fs::temp_directory_path() / "panostitchkit-coreml-XXXXXX")
                    .string();
            std::vector<char> writable(pattern.begin(), pattern.end());
            writable.push_back('\0');
            if (::mkdtemp(writable.data()) == nullptr) {
                return makeError(domain::platform, ErrorCode::ioError,
                                 "建不出解模型用的临时目录");
            }
            state->scratch = writable.data();

            const fs::path decoded = state->scratch / request.packageName;
            for (const CoreMlResource& resource : request.resources) {
                auto bytes = readVerified(
                    fs::path(request.directory) / (resource.path + ".eng.enc"),
                    resource.sha256, decoder);
                if (!bytes) return std::move(bytes).error();
                const fs::path target = decoded / resource.path;
                fs::create_directories(target.parent_path());
                std::ofstream output(target, std::ios::binary);
                output.write(
                    reinterpret_cast<const char*>(bytes.value().data()),
                    static_cast<std::streamsize>(bytes.value().size()));
                output.close();
                if (!output) {
                    return makeError(domain::platform, ErrorCode::ioError,
                                     "写不出解出来的模型数据");
                }
            }

            const fs::path root = cacheVerified(decoded);
            MLModelConfiguration* config =
                [[MLModelConfiguration alloc] init];
            config.computeUnits = static_cast<MLComputeUnits>(units);
            NSError* detail = nil;
            NSURL* url = [NSURL
                fileURLWithPath:[NSString stringWithUTF8String:root.c_str()]];
            state->model = [MLModel modelWithContentsOfURL:url
                                            configuration:config
                                                    error:&detail];
            if (state->model == nil) {
                return failure("Core ML 装不起来这个模型", detail);
            }

            // **描述必须与声明的契约一致。** 形状不符时 Core ML 不一定报错，
            // 它可能按自己的形状解释那块内存，给出一张几何错位的输出而不崩。
            MLModelDescription* description = state->model.modelDescription;
            if (!descriptionsMatch(description.inputDescriptionsByName,
                                   request.inputs)) {
                return failure("模型的输入契约与声明的不符");
            }
            if (!descriptionsMatch(description.outputDescriptionsByName,
                                   request.outputs)) {
                return failure("模型的输出契约与声明的不符");
            }
            return std::unique_ptr<CoreMlModel>{
                new CoreMlModel{std::move(state)}};
        } catch (const fs::filesystem_error& exception) {
            return makeError(domain::platform, ErrorCode::ioError,
                             exception.what());
        }
    }
}

CoreMlModel::CoreMlModel(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

CoreMlModel::~CoreMlModel() = default;

std::size_t CoreMlModel::predictionCount() const noexcept {
    return state_->predictions;
}

Result<std::vector<std::vector<float>>> CoreMlModel::predict(
    std::span<const std::span<const float>> inputs) const {
    if (inputs.size() != state_->inputs.size()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入路数与模型声明的不一致");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const CoreMlTensor& tensor = state_->inputs[index];
        if (tensor.type != CoreMlDataType::float32) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "输入只接 float32 的模型张量：" + tensor.name);
        }
        if (inputs[index].size() != tensor.elementCount()) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "输入张量的元素数与声明不符：" + tensor.name);
        }
        // **非有限值在进模型之前就拦住。** 让它进去的话输出会是一片 NaN，
        // 而那看起来像是模型坏了。
        for (float value : inputs[index]) {
            if (!std::isfinite(value)) {
                return makeError(domain::platform, ErrorCode::invalidArgument,
                                 "输入张量里有非有限值：" + tensor.name);
            }
        }
    }

    @autoreleasepool {
        NSError* detail = nil;
        NSMutableDictionary* features = [NSMutableDictionary dictionary];
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            const CoreMlTensor& tensor = state_->inputs[index];
            // 同步预测持有调用方的存储，所以 deallocator 为空是对的：
            // 这块内存的生存期由调用方保证，返回之后 Core ML 不再引用它。
            MLMultiArray* array = [[MLMultiArray alloc]
                initWithDataPointer:const_cast<float*>(inputs[index].data())
                              shape:shapeArray(tensor.shape)
                           dataType:MLMultiArrayDataTypeFloat32
                            strides:denseStrides(tensor.shape)
                        deallocator:nil
                              error:&detail];
            if (array == nil) {
                return failure("包不出输入张量：" + tensor.name, detail);
            }
            features[@(tensor.name.c_str())] =
                [MLFeatureValue featureValueWithMultiArray:array];
        }
        MLDictionaryFeatureProvider* provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:features
                                                             error:&detail];
        if (provider == nil) return failure("建不出模型输入", detail);

        id<MLFeatureProvider> predicted =
            [state_->model predictionFromFeatures:provider error:&detail];
        if (predicted == nil) return failure("Core ML 预测失败", detail);

        std::vector<std::vector<float>> results;
        results.reserve(state_->outputs.size());
        for (const CoreMlTensor& tensor : state_->outputs) {
            MLMultiArray* array =
                [predicted featureValueForName:@(tensor.name.c_str())]
                    .multiArrayValue;
            if (array == nil || array.dataType != coreMlType(tensor.type) ||
                ![array.shape isEqualToArray:shapeArray(tensor.shape)] ||
                array.strides.count != tensor.shape.size()) {
                return failure("输出张量的形状与声明不符：" + tensor.name);
            }
            // **按 stride 读，不按密集布局读。** Core ML 返回的数组可能是
            // padded 的；按密集布局读会整幅错位，而那不会报错。
            std::vector<std::size_t> strides(tensor.shape.size());
            for (std::size_t axis = 0; axis < strides.size(); ++axis) {
                const long long stride = array.strides[axis].longLongValue;
                if (stride <= 0) {
                    return failure("输出张量的跨度不合法：" + tensor.name);
                }
                strides[axis] = static_cast<std::size_t>(stride);
            }
            const void* raw = array.dataPointer;
            if (raw == nullptr) {
                return failure("输出张量没有数据：" + tensor.name);
            }
            const bool half = tensor.type == CoreMlDataType::float16;
            const auto* floats = static_cast<const float*>(raw);
            const auto* halves = static_cast<const std::uint16_t*>(raw);
            std::vector<float> values(tensor.elementCount());
            // 逐元素按多维下标寻址。维数不固定，所以用一个进位计数器而不是
            // 写死四层循环——写死的那一版只能处理四维张量。
            std::vector<std::size_t> cursor(tensor.shape.size(), 0);
            for (std::size_t flat = 0; flat < values.size(); ++flat) {
                std::size_t offset = 0;
                for (std::size_t axis = 0; axis < cursor.size(); ++axis) {
                    offset += cursor[axis] * strides[axis];
                }
                // float16 时解半精度。指数位全 1 就是非有限，与先解码再
                // `isfinite` 等价，但不必先把 NaN 搬进浮点寄存器。
                const float value =
                    half ? decodeBinary16(halves[offset]) : floats[offset];
                if (!std::isfinite(value)) {
                    return failure("输出张量里有非有限值：" + tensor.name);
                }
                values[flat] = value;
                for (std::size_t axis = cursor.size(); axis-- > 0;) {
                    if (++cursor[axis] < tensor.shape[axis]) break;
                    cursor[axis] = 0;
                }
            }
            results.push_back(std::move(values));
        }
        ++state_->predictions;
        return results;
    }
}

}  // namespace pano::platforms::apple

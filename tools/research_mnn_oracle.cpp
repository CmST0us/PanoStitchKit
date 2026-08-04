// 面向研究的 DJI Studio 内置 MNN ABI 探针。
//
// 本文件刻意不加入任一构建系统：逆向流程可借它查询应用内模型和运行时，
// 正式发布的 PanoStitchKit 仍然不依赖 MNN。

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

enum MNNForwardType {
  MNN_FORWARD_CPU = 0,
};

namespace HNN {

class BackendConfig;
class Session;

struct ScheduleConfig {
  std::vector<std::string> saveTensors;
  MNNForwardType type = MNN_FORWARD_CPU;
  int numThread = 4;
  std::vector<std::string> path;
  std::vector<std::string> outputPath;
  enum PathMode { Op = 0, Tensor = 1 } mode = Op;
  BackendConfig* backendConfig = nullptr;
  void* sharedContext = nullptr;
};

static_assert(sizeof(ScheduleConfig) == 0x68,
              "MNN 3.1.2 ScheduleConfig ABI mismatch");

class Tensor {
 public:
  enum DimensionType { TENSORFLOW = 0, CAFFE = 1, CAFFE_C4 = 2 };
  enum MapType { MAP_TENSOR_READ = 0, MAP_TENSOR_WRITE = 1 };

  static Tensor* createHostTensorFromDevice(const Tensor* tensor,
                                            bool copy_data);
  static void destroy(Tensor* tensor);
  std::size_t size() const;
  std::vector<int> shape() const;
  DimensionType getDimensionType() const;
  void* map(MapType map_type, DimensionType dim_type);
  void unmap(MapType map_type, DimensionType dim_type, void* map_ptr);
};

class TensorUtils {
 public:
  static int getDimType(const Tensor* tensor);
};

class OperatorInfo {
 public:
  const std::string& name() const;
  const std::string& type() const;
  float flops() const;
};

class Interpreter {
 public:
  static Interpreter* createFromFile(const char* file);
  static void destroy(Interpreter* net);
  Session* createSession(const ScheduleConfig& config);
  void releaseSession(Session* session);
  Tensor* getSessionInput(const Session* session, const char* name);
  Tensor* getSessionOutput(const Session* session, const char* name);
  int runSessionWithCallBackInfo(
      const Session* session,
      const std::function<bool(const std::vector<Tensor*>&,
                               const OperatorInfo*)>& before,
      const std::function<bool(const std::vector<Tensor*>&,
                               const OperatorInfo*)>& after,
      bool sync) const;
};

}  // namespace HNN

namespace {

std::string shapeString(const HNN::Tensor* tensor) {
  if (tensor == nullptr) return "<null>";
  const auto shape = tensor->shape();
  std::string result = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) result += ',';
    result += std::to_string(shape[i]);
  }
  result += "]";
  return result;
}

void fillInput(HNN::Tensor* tensor, int input_index,
               const std::string& pattern) {
  if (tensor == nullptr) return;
  void* mapped = tensor->map(HNN::Tensor::MAP_TENSOR_WRITE,
                             HNN::Tensor::CAFFE);
  if (mapped != nullptr) {
    auto* values = static_cast<float*>(mapped);
    const auto shape = tensor->shape();
    const std::size_t count = tensor->size() / sizeof(float);
    if (pattern == "coord" && shape.size() == 4) {
      const int channels = shape[1];
      const int height = shape[2];
      const int width = shape[3];
      for (int c = 0; c < channels; ++c) {
        for (int y = 0; y < height; ++y) {
          for (int x = 0; x < width; ++x) {
            values[(static_cast<std::size_t>(c) * height + y) * width + x] =
                static_cast<float>(input_index * 10000 + c * 1000 + y * 10 + x);
          }
        }
      }
    } else if (pattern == "byte") {
      for (std::size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(
            (i * 37 + static_cast<std::size_t>(input_index) * 53) % 256);
      }
    } else if (pattern == "signal") {
      for (std::size_t i = 0; i < count; ++i) {
        values[i] = 0.75f * std::sin(static_cast<float>(i + input_index * 17) *
                                     0.0137f);
      }
    } else {
      std::memset(mapped, 0, tensor->size());
    }
    tensor->unmap(HNN::Tensor::MAP_TENSOR_WRITE, HNN::Tensor::CAFFE, mapped);
  }
}

void printStats(HNN::Tensor* tensor) {
  if (tensor == nullptr) return;
  const int physical_format = HNN::TensorUtils::getDimType(tensor);
  HNN::Tensor* host = HNN::Tensor::createHostTensorFromDevice(tensor, true);
  if (host == nullptr) return;
  void* mapped = host->map(HNN::Tensor::MAP_TENSOR_READ,
                           HNN::Tensor::CAFFE);
  if (mapped == nullptr) {
    HNN::Tensor::destroy(host);
    return;
  }
  const auto* values = static_cast<const float*>(mapped);
  const std::size_t raw_count = host->size() / sizeof(float);
  const auto shape = host->shape();
  const bool packed_c4 = physical_format == 2 && shape.size() == 4;
  const std::size_t count =
      shape.size() == 4
          ? static_cast<std::size_t>(shape[0]) * shape[1] * shape[2] * shape[3]
          : raw_count;
  const auto logicalValue = [&](std::size_t logical_index) {
    if (!packed_c4) return values[logical_index];
    const std::size_t width = shape[3];
    const std::size_t height = shape[2];
    const std::size_t channels = shape[1];
    const std::size_t x = logical_index % width;
    logical_index /= width;
    const std::size_t y = logical_index % height;
    logical_index /= height;
    const std::size_t c = logical_index % channels;
    const std::size_t n = logical_index / channels;
    return values[((((n * ((channels + 3) / 4) + c / 4) * height + y) *
                     width + x) *
                        4 +
                    c % 4)];
  };
  float minimum = std::numeric_limits<float>::infinity();
  float maximum = -std::numeric_limits<float>::infinity();
  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const float value = logicalValue(i);
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
    sum += value;
  }
  std::cout << " stats(min=" << minimum << " max=" << maximum
            << " mean=" << (count ? sum / count : 0.0) << ") row0={";
  const std::size_t row_count =
      shape.size() == 4 ? std::min<std::size_t>(shape[3], 24) :
                          std::min<std::size_t>(count, 24);
  for (std::size_t i = 0; i < row_count; ++i) {
    if (i != 0) std::cout << ',';
    std::cout << logicalValue(i);
  }
  std::cout << "} dim=" << static_cast<int>(host->getDimensionType())
            << " format=" << physical_format;
  host->unmap(HNN::Tensor::MAP_TENSOR_READ, HNN::Tensor::CAFFE, mapped);
  HNN::Tensor::destroy(host);
}

void printTensorList(const std::vector<HNN::Tensor*>& tensors) {
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (i != 0) std::cout << ' ';
    std::cout << shapeString(tensors[i]);
  }
}

void writeNchwTensor(HNN::Tensor* tensor, const std::string& path) {
  if (tensor == nullptr || HNN::TensorUtils::getDimType(tensor) != 1) return;
  HNN::Tensor* host = HNN::Tensor::createHostTensorFromDevice(tensor, true);
  if (host == nullptr) return;
  void* mapped = host->map(HNN::Tensor::MAP_TENSOR_READ,
                           HNN::Tensor::CAFFE);
  if (mapped != nullptr) {
    std::ofstream output(path, std::ios::binary);
    output.write(static_cast<const char*>(mapped),
                 static_cast<std::streamsize>(host->size()));
    host->unmap(HNN::Tensor::MAP_TENSOR_READ, HNN::Tensor::CAFFE, mapped);
  }
  HNN::Tensor::destroy(host);
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = argc > 1 ? argv[1] : "/private/tmp/nn_color.mnn";
  const std::string stats_filter = argc > 2 ? argv[2] : "";
  const std::string pattern = argc > 3 ? argv[3] : "zero";
  const std::string dump_prefix = argc > 4 ? argv[4] : "";
  std::cerr << "oracle: createFromFile\n";
  auto* net = HNN::Interpreter::createFromFile(model);
  if (net == nullptr) {
    std::cerr << "failed to open " << model << '\n';
    return 2;
  }

  HNN::ScheduleConfig config;
  config.type = MNN_FORWARD_CPU;
  config.numThread = 1;
  if (!stats_filter.empty()) config.saveTensors.push_back(stats_filter);
  std::cerr << "oracle: createSession sizeof(config)=" << sizeof(config) << '\n';
  auto* session = net->createSession(config);
  if (session == nullptr) {
    std::cerr << "failed to create session\n";
    HNN::Interpreter::destroy(net);
    return 3;
  }
  std::cerr << "oracle: session ready\n";

  const bool pis_flow_ai = std::string(model).find("pis_flow") !=
                           std::string::npos;
  const std::vector<std::string> input_names = pis_flow_ai
      ? std::vector<std::string>{"input0", "input1"}
      : std::vector<std::string>{"up_seam", "dn_seam"};
  const std::vector<std::string> output_names = pis_flow_ai
      ? std::vector<std::string>{"output0", "output1"}
      : std::vector<std::string>{"g_up29", "g_dn29", "g_up29_add",
                                 "g_dn29_add"};
  int input_index = 0;
  for (const std::string& name : input_names) {
    std::cerr << "oracle: query input " << name << '\n';
    auto* tensor = net->getSessionInput(session, name.c_str());
    std::cout << "input " << name << ' ' << shapeString(tensor)
              << " bytes=" << (tensor ? tensor->size() : 0)
              << " dim=" << (tensor ? static_cast<int>(tensor->getDimensionType()) : -1)
              << '\n';
    fillInput(tensor, input_index++, pattern);
    if (pattern != "zero") {
      std::cout << "input-check " << name;
      printStats(tensor);
      std::cout << '\n';
    }
  }
  for (const std::string& name : output_names) {
    std::cerr << "oracle: query output " << name << '\n';
    auto* tensor = net->getSessionOutput(session, name.c_str());
    std::cout << "output " << name << ' ' << shapeString(tensor)
              << " bytes=" << (tensor ? tensor->size() : 0) << '\n';
  }
  int op_index = 0;
  const auto before = [&op_index](const std::vector<HNN::Tensor*>& tensors,
                                  const HNN::OperatorInfo* info) {
    std::cout << std::setw(3) << op_index << " before "
              << (info ? info->type() : "<null>") << ' '
              << (info ? info->name() : "<unnamed>") << " : ";
    printTensorList(tensors);
    std::cout << '\n';
    return true;
  };
  const auto after = [&op_index, &stats_filter](
                         const std::vector<HNN::Tensor*>& tensors,
                         const HNN::OperatorInfo* info) {
    std::cout << std::setw(3) << op_index << " after  "
              << (info ? info->type() : "<null>") << ' '
              << (info ? info->name() : "<unnamed>") << " : ";
    printTensorList(tensors);
    if (!stats_filter.empty() && info &&
        info->name().find(stats_filter) != std::string::npos) {
      for (auto* tensor : tensors) printStats(tensor);
    }
    std::cout << '\n';
    ++op_index;
    return true;
  };

  const int result =
      net->runSessionWithCallBackInfo(session, before, after, true);
  std::cerr << "oracle: callback run returned " << result << '\n';
  if (!stats_filter.empty()) {
    auto* saved = net->getSessionOutput(session, stats_filter.c_str());
    std::cout << "saved " << stats_filter << ' ' << shapeString(saved);
    printStats(saved);
    std::cout << '\n';
  }
  for (const std::string& name : output_names) {
    if (auto* output = net->getSessionOutput(session, name.c_str())) {
      std::cout << "final " << name;
      printStats(output);
      std::cout << '\n';
    }
  }
  if (!dump_prefix.empty()) {
    const char* first_output = pis_flow_ai ? "output0" : "g_up29";
    const char* second_output = pis_flow_ai ? "output1" : "g_dn29";
    writeNchwTensor(net->getSessionOutput(session, first_output),
                    dump_prefix + "_first.bin");
    writeNchwTensor(net->getSessionOutput(session, second_output),
                    dump_prefix + "_second.bin");
  }
  std::cout << "run result=" << result << '\n';

  net->releaseSession(session);
  HNN::Interpreter::destroy(net);
  return result == 0 ? 0 : 4;
}

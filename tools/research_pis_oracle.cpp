// 研究专用：探测 DJI Studio 随附 PIS 实现的 ABI。
//
// 本文件刻意不进入任何正式构建。它在运行时加载本机 framework，让逆向测试
// 能把产品 CPU helper 用作数值 oracle；正式交付的 SDK 从不加载或链接 DJI 代码。

#include <dlfcn.h>

#include <CoreVideo/CoreVideo.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kFramework =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/DualStitcher";

struct StitchRect {
  int x = 0;
  int y = 0;
  int width = 0;
  int height = 0;
};

template <typename Function>
Function loadSymbol(void* image, const char* name) {
  dlerror();
  void* address = dlsym(image, name);
  if (const char* error = dlerror(); error != nullptr) {
    throw std::runtime_error(std::string("dlsym: ") + error);
  }
  return reinterpret_cast<Function>(address);
}

template <typename Function>
Function loadLocalSymbol(void* image, std::uintptr_t arm64_offset,
                         std::uintptr_t x86_64_offset) {
  const auto anchor = loadSymbol<void*>(
      image,
      "_ZN17stitching_modules13PISFlowAB_Sep19gradientDescentFlowERfS1_RKfPKhS5_PS2_S6_ffiiiiS1_S1_RNS_10StitchRectES8_S5_S5_fffffi");
  Dl_info information{};
  if (dladdr(anchor, &information) == 0 || information.dli_fbase == nullptr) {
    throw std::runtime_error("dladdr failed for DualStitcher anchor");
  }
#if defined(__aarch64__) || defined(__arm64__)
  (void)x86_64_offset;
  const std::uintptr_t offset = arm64_offset;
#elif defined(__x86_64__)
  (void)arm64_offset;
  const std::uintptr_t offset = x86_64_offset;
#else
#error Unsupported research-oracle architecture
#endif
  return reinterpret_cast<Function>(
      reinterpret_cast<std::uintptr_t>(information.dli_fbase) + offset);
}

using ComputePatchBox = bool (*)(int, int, float, float, int, int, int,
                                  int, int, int, int, StitchRect&,
                                  StitchRect&);

using ProcessPatchMeanNorm = float (*)(
    float&, float&, float&, const std::uint8_t*, const std::uint8_t*,
    const float*, const float*, int, int, float, float, float, float, int,
    int, float, float, float, const std::uint8_t*, const std::uint8_t*);

using PISFwdCPU = void (*)(
    void*, CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef,
    CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef,
    CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef,
    CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef,
    CVPixelBufferRef, int);

using PISBwdCPU = void (*)(
    void*, CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef&,
    CVPixelBufferRef&, CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef,
    CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef, CVPixelBufferRef,
    CVPixelBufferRef, CVPixelBufferRef, int);

using GradientDescent = void (*)(
    void*, float&, float&, const float&, const std::uint8_t*,
    const std::uint8_t*, const float*, const float*, float, float, int, int,
    int, int, float&, float&, StitchRect&, StitchRect&, const std::uint8_t*,
    const std::uint8_t*, float, float, float, float, float, int);

void releaseBytes(void*, const void*) {}

class BytePixelBuffer {
 public:
  BytePixelBuffer(int width, int height)
      : width_(width), height_(height), values_(width * height) {
    const CVReturn status = CVPixelBufferCreateWithBytes(
        kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent8,
        values_.data(), width, releaseBytes, nullptr, nullptr, &buffer_);
    if (status != kCVReturnSuccess) {
      throw std::runtime_error("CVPixelBufferCreateWithBytes(L008) failed");
    }
  }

  ~BytePixelBuffer() {
    if (buffer_ != nullptr) CVPixelBufferRelease(buffer_);
  }

  BytePixelBuffer(const BytePixelBuffer&) = delete;
  BytePixelBuffer& operator=(const BytePixelBuffer&) = delete;

  CVPixelBufferRef get() const { return buffer_; }
  std::vector<std::uint8_t>& values() { return values_; }
  const std::vector<std::uint8_t>& values() const { return values_; }
  int width() const { return width_; }
  int height() const { return height_; }

 private:
  int width_ = 0;
  int height_ = 0;
  std::vector<std::uint8_t> values_;
  CVPixelBufferRef buffer_ = nullptr;
};

class FloatPixelBuffer {
 public:
  FloatPixelBuffer(int width, int height)
      : width_(width), height_(height), values_(width * height) {
    const CVReturn status = CVPixelBufferCreateWithBytes(
        kCFAllocatorDefault, width, height,
        kCVPixelFormatType_OneComponent32Float, values_.data(),
        width * sizeof(float), releaseBytes, nullptr, nullptr, &buffer_);
    if (status != kCVReturnSuccess) {
      throw std::runtime_error("CVPixelBufferCreateWithBytes(L00f) failed");
    }
  }

  ~FloatPixelBuffer() {
    if (buffer_ != nullptr) CVPixelBufferRelease(buffer_);
  }

  FloatPixelBuffer(const FloatPixelBuffer&) = delete;
  FloatPixelBuffer& operator=(const FloatPixelBuffer&) = delete;

  CVPixelBufferRef get() const { return buffer_; }
  std::vector<float>& values() { return values_; }
  const std::vector<float>& values() const { return values_; }
  int width() const { return width_; }
  int height() const { return height_; }

 private:
  int width_ = 0;
  int height_ = 0;
  std::vector<float> values_;
  CVPixelBufferRef buffer_ = nullptr;
};

template <typename Value, std::size_t Size>
void setObjectField(std::array<std::uint8_t, Size>& object,
                    std::size_t offset, Value value) {
  if (offset + sizeof(Value) > object.size()) {
    throw std::runtime_error("fake PIS object field is out of bounds");
  }
  std::memcpy(object.data() + offset, &value, sizeof(value));
}

int reflect101(int coordinate, int length) {
  if (length <= 1) return 0;
  while (coordinate < 0 || coordinate >= length) {
    coordinate = coordinate < 0 ? -coordinate : coordinate;
    if (coordinate >= length) coordinate = 2 * length - coordinate - 2;
  }
  return coordinate;
}

void lock(CVPixelBufferRef buffer) {
  if (CVPixelBufferLockBaseAddress(buffer, 0) != kCVReturnSuccess) {
    throw std::runtime_error("CVPixelBufferLockBaseAddress failed");
  }
}

void unlock(CVPixelBufferRef buffer) {
  CVPixelBufferUnlockBaseAddress(buffer, 0);
}

void printRect(const char* name, const StitchRect& rect) {
  std::cout << name << "={" << rect.x << ',' << rect.y << ',' << rect.width
            << ',' << rect.height << "}\n";
}

int runSmoke(void* image) {
  const auto compute =
      loadLocalSymbol<ComputePatchBox>(image, 0xb6d28, 0xde88a);
  const auto process =
      loadLocalSymbol<ProcessPatchMeanNorm>(image, 0xb6f08, 0xdeac1);

  StitchRect source_box;
  StitchRect target_box;
  const bool box_valid = compute(0, 0, 0.0f, 0.0f, 2, 2, 16, 16, 8, 5, 2,
                                 source_box, target_box);
  std::cout << "computePatchBox valid=" << box_valid << '\n';
  printRect("source", source_box);
  printRect("target", target_box);

  constexpr int width = 16;
  constexpr int height = 16;
  std::vector<std::uint8_t> source(width * height);
  std::vector<std::uint8_t> target(width * height);
  std::vector<std::uint8_t> mask(width * height, 255);
  std::vector<float> gradient_x(width * height);
  std::vector<float> gradient_y(width * height);
  float sum_x = 0.0f;
  float sum_y = 0.0f;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int index = y * width + x;
      source[index] = static_cast<std::uint8_t>((17 * x + 11 * y) & 255);
      target[index] = source[index];
      gradient_x[index] = static_cast<float>((x % 5) - 2);
      gradient_y[index] = static_cast<float>((y % 7) - 3);
      if (x < 8 && y < 8) {
        sum_x += gradient_x[index];
        sum_y += gradient_y[index];
      }
    }
  }

  float delta_x = -1.0f;
  float delta_y = -1.0f;
  float error = -1.0f;
  const float returned = process(
      delta_x, delta_y, error, source.data(), target.data(),
      gradient_x.data(), gradient_y.data(), width, width, 1.0f, 0.0f, 0.0f,
      0.0f, 8, 8, sum_x, sum_y, 1.0f, mask.data(), mask.data());
  std::cout << std::setprecision(9) << "processPatchMeanNorm return="
            << returned << " error=" << error << " delta={" << delta_x
            << ',' << delta_y << "}\n";
  return returned == 0.0f && error == 0.0f ? EXIT_SUCCESS : EXIT_FAILURE;
}

int runBoxes(void* image) {
  const auto compute =
      loadLocalSymbol<ComputePatchBox>(image, 0xb6d28, 0xde88a);
  constexpr int width = 37;
  const char* height_text = std::getenv("PIS_HEIGHT");
  const int height = height_text == nullptr ? 31 : std::stoi(height_text);
  constexpr int patch_size = 8;
  constexpr int patch_stride = 5;
  constexpr int patch_width = (width - patch_size) / patch_stride + 1;
  const int patch_height = (height - patch_size) / patch_stride + 1;
  constexpr std::array<float, 13> flows = {
      -9.1f, -4.7f, -2.1f, -1.2f, -0.2f, 0.0f, 0.2f,
      0.8f,  1.2f,  2.1f,  4.7f,  9.1f, 23.9f};

  for (int patch_y = 0; patch_y < patch_height; ++patch_y) {
    for (float flow_y : flows) {
      StitchRect source_box;
      StitchRect target_box;
      const bool valid = compute(
          patch_y, 0, 0.0f, flow_y, patch_width, patch_height, height,
          width, patch_size, patch_stride, 2, source_box, target_box);
      std::cout << "y=" << patch_y << " dy=" << flow_y
                << " valid=" << valid << " src={" << source_box.x << ','
                << source_box.y << ',' << source_box.width << ','
                << source_box.height << "} dst={" << target_box.x << ','
                << target_box.y << ',' << target_box.width << ','
                << target_box.height << "}\n";
    }
  }
  for (int patch_x = 0; patch_x < patch_width; ++patch_x) {
    for (float flow_x : flows) {
      StitchRect source_box;
      StitchRect target_box;
      const bool valid = compute(
          2, patch_x, flow_x, 0.0f, patch_width, patch_height, height,
          width, patch_size, patch_stride, 2, source_box, target_box);
      std::cout << "x=" << patch_x << " dx=" << flow_x
                << " valid=" << valid << " src={" << source_box.x << ','
                << source_box.y << ',' << source_box.width << ','
                << source_box.height << "} dst={" << target_box.x << ','
                << target_box.y << ',' << target_box.width << ','
                << target_box.height << "}\n";
    }
  }
  return EXIT_SUCCESS;
}

int runPis(void* image, int context_mode, int scale, bool scores_only = false,
           int point_x = -1, int point_y = -1, float point_horizontal = 0.0f,
           float point_vertical = 0.0f, bool descent_only = false) {
  const auto pis = loadSymbol<PISFwdCPU>(
      image,
      "_ZN17stitching_modules13PISFlowAB_Sep12PISFwdCPUNewEP10__CVBufferS2_S2_S2_S2_S2_S2_S2_S2_S2_S2_S2_S2_S2_S2_S2_i");

  constexpr int width = 37;
  const char* height_text = std::getenv("PIS_HEIGHT");
  const int height = height_text == nullptr ? 31 : std::stoi(height_text);
  constexpr int patch_size = 8;
  constexpr int patch_stride = 5;
  constexpr int patch_width = (width - patch_size) / patch_stride + 1;
  const int patch_height = (height - patch_size) / patch_stride + 1;

  BytePixelBuffer source(width, height);
  BytePixelBuffer target(width, height);
  BytePixelBuffer source_mask(width, height);
  BytePixelBuffer target_mask(width, height);
  FloatPixelBuffer gradient_x(width, height);
  FloatPixelBuffer gradient_y(width, height);
  FloatPixelBuffer sum_y(width, height);
  FloatPixelBuffer sum_x(width, height);
  FloatPixelBuffer tensor_xx(width, height);
  FloatPixelBuffer tensor_yy(width, height);
  FloatPixelBuffer tensor_xy(width, height);
  FloatPixelBuffer sparse_error(patch_width, patch_height);
  FloatPixelBuffer sparse_horizontal(width, height);
  FloatPixelBuffer sparse_vertical(width, height);
  FloatPixelBuffer initial_horizontal(width, height);
  FloatPixelBuffer initial_vertical(width, height);

  if (std::getenv("PIS_INITIAL_PATTERN") != nullptr) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int index = y * width + x;
        initial_horizontal.values()[index] =
            0.025f + 0.0075f * static_cast<float>(x % 17) -
            0.0025f * static_cast<float>(y % 5);
        initial_vertical.values()[index] =
            0.15f + 0.0175f * static_cast<float>(y % 19) +
            0.005f * static_cast<float>(x % 7);
      }
    }
  }

  std::fill(source_mask.values().begin(), source_mask.values().end(), 255);
  std::fill(target_mask.values().begin(), target_mask.values().end(), 255);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const float wave = 42.0f * std::sin(0.31f * static_cast<float>(x)) +
                         37.0f * std::cos(0.27f * static_cast<float>(y));
      const int value = std::clamp(
          static_cast<int>(128.0f + wave + ((x * 13 + y * 7) % 31)), 0,
          255);
      source.values()[y * width + x] = static_cast<std::uint8_t>(value);
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const char* shift_text = std::getenv("PIS_SHIFT");
      const int shift = shift_text == nullptr ? 2 : std::atoi(shift_text);
      const char* noise_text = std::getenv("PIS_NOISE_AMPLITUDE");
      const int noise_amplitude = noise_text == nullptr
          ? (std::getenv("PIS_LOW_RELIABILITY") == nullptr ? 0 : 50)
          : std::max(0, std::atoi(noise_text));
      const int source_y = std::clamp(y - shift, 0, height - 1);
      int value = source.values()[source_y * width + x];
      if (noise_amplitude > 0) {
        const int range = noise_amplitude * 2 + 1;
        value = std::clamp(
            value + ((x * 29 + y * 47 + 13) % range) - noise_amplitude,
            0, 255);
      }
      target.values()[y * width + x] = static_cast<std::uint8_t>(value);
    }
  }

  for (int y = 0; y < height; ++y) {
    const int top = reflect101(y - 1, height);
    const int bottom = reflect101(y + 1, height);
    for (int x = 0; x < width; ++x) {
      const int left = reflect101(x - 1, width);
      const int right = reflect101(x + 1, width);
      const auto at = [&](int sample_x, int sample_y) {
        return static_cast<float>(source.values()[sample_y * width + sample_x]);
      };
      gradient_x.values()[y * width + x] =
          (at(right, top) + at(right, bottom) - at(left, top) -
           at(left, bottom)) +
          2.0f * (at(right, y) - at(left, y));
      gradient_y.values()[y * width + x] =
          (at(left, bottom) + at(right, bottom) - at(left, top) -
           at(right, top)) +
          2.0f * (at(x, bottom) - at(x, top));
    }
  }

  for (int patch_y = 0; patch_y < patch_height; ++patch_y) {
    for (int patch_x = 0; patch_x < patch_width; ++patch_x) {
      float gx_sum = 0.0f;
      float gy_sum = 0.0f;
      float xx = 0.0f;
      float yy = 0.0f;
      float xy = 0.0f;
      for (int dy = 0; dy < patch_size; ++dy) {
        for (int dx = 0; dx < patch_size; ++dx) {
          const int pixel =
              (patch_y * patch_stride + dy) * width +
              patch_x * patch_stride + dx;
          const float gx = gradient_x.values()[pixel];
          const float gy = gradient_y.values()[pixel];
          gx_sum += gx;
          gy_sum += gy;
          xx += gx * gx;
          yy += gy * gy;
          xy += gx * gy;
        }
      }
      const int index = patch_y * width + patch_x;
      sum_x.values()[index] = gx_sum;
      sum_y.values()[index] = gy_sum;
      tensor_xx.values()[index] = xx;
      tensor_yy.values()[index] = yy;
      tensor_xy.values()[index] = xy;
    }
  }

  if (descent_only) {
    const auto descent = loadSymbol<GradientDescent>(
        image,
        "_ZN17stitching_modules13PISFlowAB_Sep19gradientDescentFlowERfS1_RKfPKhS5_PS2_S6_ffiiiiS1_S1_RNS_10StitchRectES8_S5_S5_fffffi");
    std::array<std::uint8_t, 0x80> object{};
    setObjectField(object, 0x08, patch_size);
    setObjectField(object, 0x0c, patch_stride);
    setObjectField(object, 0x10, 8);
    setObjectField(object, 0x28, width);
    setObjectField(object, 0x2c, height);
    setObjectField(object, 0x30, patch_width);
    setObjectField(object, 0x34, patch_height);
    setObjectField(object, 0x44, scale);
    const int tensor_index = point_y * width + point_x;
    const float xx = tensor_xx.values()[tensor_index];
    const float yy = tensor_yy.values()[tensor_index];
    const float xy = tensor_xy.values()[tensor_index];
    const float determinant = std::max(0.001f, xx * yy - xy * xy);
    float delta_x = 0.0f;
    float delta_y = 0.0f;
    float raw_error = 1.0e10f;
    float horizontal = point_horizontal;
    float vertical = point_vertical;
    StitchRect source_box;
    StitchRect target_box;
    const float flow_limit = std::ldexp(0.2f, scale);
    descent(object.data(), delta_x, delta_y, raw_error,
            source.values().data(), target.values().data(),
            gradient_x.values().data(), gradient_y.values().data(),
            sum_x.values()[tensor_index], sum_y.values()[tensor_index],
            point_y, point_x, width, width, horizontal, vertical, source_box,
            target_box, source_mask.values().data(), target_mask.values().data(),
            yy / determinant, -xy / determinant, xx / determinant, flow_limit,
            flow_limit, 1);
    std::cout << std::setprecision(9) << horizontal << ' ' << vertical << ' '
              << delta_x << ' ' << delta_y << ' ' << raw_error << '\n';
    return EXIT_SUCCESS;
  }

  if (scores_only) {
    const auto compute =
        loadLocalSymbol<ComputePatchBox>(image, 0xb6d28, 0xde88a);
    const auto process =
        loadLocalSymbol<ProcessPatchMeanNorm>(image, 0xb6f08, 0xdeac1);
    constexpr std::array<float, 19> candidate_vertical = {
        -8.0f, -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f,
        -0.8f, -0.5f, -0.4f, -0.2f, 0.0f, 0.2f, 0.5f,
        0.8f,  1.0f,  1.5f,  2.0f,  8.0f};
    const auto evaluate = [&](int patch_x, int patch_y, float flow_x,
                              float flow_y) {
      const int tensor_index = patch_y * width + patch_x;
      StitchRect source_box;
      StitchRect target_box;
      const bool valid = compute(
          patch_y, patch_x, flow_x, flow_y, patch_width, patch_height,
          height, width, patch_size, patch_stride, 2, source_box,
          target_box);
      float delta_x = 0.0f;
      float delta_y = 0.0f;
      float error = 1.0e10f;
      float normalized_error = 1.0e10f;
      if (valid) {
        const float sample_x = std::clamp(
            static_cast<float>(source_box.x) + flow_x, 0.0f,
            static_cast<float>(width - 1));
        const float sample_y = std::clamp(
            static_cast<float>(source_box.y) + flow_y, 0.0f,
            static_cast<float>(height - 1));
        const float fx = sample_x - std::floor(sample_x);
        const float fy = sample_y - std::floor(sample_y);
        const float one_x = 1.0f - fx;
        const float one_y = 1.0f - fy;
        const int source_offset = source_box.y * width + source_box.x;
        const int target_offset = target_box.y * width + target_box.x;
        normalized_error = process(
            delta_x, delta_y, error,
            source.values().data() + source_offset,
            target.values().data() + target_offset,
            gradient_x.values().data() + source_offset,
            gradient_y.values().data() + source_offset, width, width,
            one_x * one_y, fx * one_y, one_x * fy, fx * fy,
            source_box.width, source_box.height,
            sum_x.values()[tensor_index], sum_y.values()[tensor_index], 1.0f,
            source_mask.values().data() + source_offset,
            target_mask.values().data() + target_offset);
      }
      return std::array<float, 4>{normalized_error, delta_x, delta_y, error};
    };
    std::cout << std::setprecision(9);
    if (point_x >= 0 && point_y >= 0) {
      const auto result = evaluate(point_x, point_y, point_horizontal,
                                   point_vertical);
      std::cout << result[0] << ' ' << result[1] << ' ' << result[2] << ' '
                << result[3] << '\n';
      return EXIT_SUCCESS;
    }
    for (int patch_y = 0; patch_y < patch_height; ++patch_y) {
      for (int patch_x = 0; patch_x < patch_width; ++patch_x) {
        std::cout << "patch=" << patch_x << ',' << patch_y;
        for (float flow_y : candidate_vertical) {
          const auto result = evaluate(patch_x, patch_y, 0.0f, flow_y);
          std::cout << " " << flow_y << ':' << result[0] << ':' << result[1]
                    << ':' << result[2] << ':' << result[3];
        }
        std::cout << '\n';
      }
    }
    return EXIT_SUCCESS;
  }

  std::array<std::uint8_t, 0x80> object{};
  std::array<std::uint8_t, 0x1a0> context{};
  setObjectField(object, 0x04, 1);
  setObjectField(object, 0x08, patch_size);
  setObjectField(object, 0x0c, patch_stride);
  setObjectField(object, 0x10, 8);
  setObjectField(object, 0x28, width);
  setObjectField(object, 0x2c, height);
  setObjectField(object, 0x30, patch_width);
  setObjectField(object, 0x34, patch_height);
  setObjectField(object, 0x3c, -1);
  setObjectField(object, 0x40, 1);
  setObjectField(object, 0x44, scale);
  setObjectField(object, 0x48, 5);
  setObjectField(context, 0x194, context_mode);
  setObjectField(object, 0x68, context.data());

  const std::array<CVPixelBufferRef, 16> buffers = {
      source.get(),          target.get(),
      source_mask.get(),     target_mask.get(),
      gradient_x.get(),      gradient_y.get(),
      sum_y.get(),           sum_x.get(),
      tensor_xx.get(),       tensor_yy.get(),
      tensor_xy.get(),       sparse_error.get(),
      sparse_horizontal.get(), sparse_vertical.get(),
      initial_horizontal.get(), initial_vertical.get()};
  const char* direction_text = std::getenv("PIS_DIRECTION");
  const int direction = direction_text == nullptr
      ? 1
      : std::stoi(direction_text);
  for (CVPixelBufferRef buffer : buffers) lock(buffer);
  pis(object.data(), buffers[0], buffers[1], buffers[2], buffers[3],
      buffers[4], buffers[5], buffers[6], buffers[7], buffers[8], buffers[9],
      buffers[10], buffers[11], buffers[12], buffers[13], buffers[14],
      buffers[15], direction);
  CVPixelBufferRef sparse_horizontal_result = buffers[12];
  CVPixelBufferRef sparse_vertical_result = buffers[13];
  if (std::getenv("PIS_BWD") != nullptr) {
    const auto bwd = loadSymbol<PISBwdCPU>(
        image,
        "_ZN17stitching_modules13PISFlowAB_Sep9PISBwdCPUEP10__CVBufferS2_RS2_S3_S2_S2_S2_S2_S2_S2_S2_S2_S2_i");
    CVPixelBufferRef gradient_x_result = buffers[4];
    CVPixelBufferRef gradient_y_result = buffers[5];
    bwd(object.data(), buffers[0], buffers[1], gradient_x_result,
        gradient_y_result, buffers[6], buffers[7], buffers[2], buffers[8],
        buffers[9], buffers[10], buffers[3], sparse_horizontal_result,
        sparse_vertical_result, direction);
  }
  const auto* sparse_horizontal_values = static_cast<const float*>(
      CVPixelBufferGetBaseAddress(sparse_horizontal_result));
  const auto* sparse_vertical_values = static_cast<const float*>(
      CVPixelBufferGetBaseAddress(sparse_vertical_result));
  const std::size_t sparse_horizontal_stride =
      CVPixelBufferGetBytesPerRow(sparse_horizontal_result) / sizeof(float);
  const std::size_t sparse_vertical_stride =
      CVPixelBufferGetBytesPerRow(sparse_vertical_result) / sizeof(float);
  for (auto iterator = buffers.rbegin(); iterator != buffers.rend(); ++iterator) {
    unlock(*iterator);
  }

  std::cout << std::setprecision(9) << "PIS mode=" << context_mode
            << " scale=" << scale << " direction=" << direction
            << " bwd=" << (std::getenv("PIS_BWD") != nullptr)
            << " grid=" << patch_width << 'x' << patch_height << '\n';
  for (int patch_y = 0; patch_y < patch_height; ++patch_y) {
    for (int patch_x = 0; patch_x < patch_width; ++patch_x) {
      const std::size_t horizontal_index =
          static_cast<std::size_t>(patch_y) * sparse_horizontal_stride +
          static_cast<std::size_t>(patch_x);
      const std::size_t vertical_index =
          static_cast<std::size_t>(patch_y) * sparse_vertical_stride +
          static_cast<std::size_t>(patch_x);
      const int error_index = patch_y * patch_width + patch_x;
      std::cout << '(' << sparse_horizontal_values[horizontal_index] << ','
                << sparse_vertical_values[vertical_index] << ';'
                << sparse_error.values()[error_index] << ") ";
    }
    std::cout << '\n';
  }
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    void* image = dlopen(kFramework, RTLD_NOW | RTLD_LOCAL);
    if (image == nullptr) {
      throw std::runtime_error(std::string("dlopen: ") + dlerror());
    }
    const std::string command = argc > 1 ? argv[1] : "smoke";
    int result = EXIT_FAILURE;
    if (command == "smoke") {
      result = runSmoke(image);
    } else if (command == "boxes") {
      result = runBoxes(image);
    } else if (command == "pis") {
      const int mode = argc > 2 ? std::stoi(argv[2]) : 0;
      const int scale = argc > 3 ? std::stoi(argv[3]) : 0;
      result = runPis(image, mode, scale);
    } else if (command == "scores") {
      result = runPis(image, 0, 0, true);
    } else if (command == "point" && argc == 6) {
      result = runPis(image, 0, 0, true, std::stoi(argv[2]),
                      std::stoi(argv[3]), std::stof(argv[4]),
                      std::stof(argv[5]));
    } else if (command == "descent" && argc == 7) {
      result = runPis(image, 0, std::stoi(argv[6]), false,
                      std::stoi(argv[2]), std::stoi(argv[3]),
                      std::stof(argv[4]), std::stof(argv[5]), true);
    }
    dlclose(image);
    return result;
  } catch (const std::exception& error) {
    std::cerr << "research_pis_oracle: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

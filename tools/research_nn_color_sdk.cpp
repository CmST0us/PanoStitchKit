// 研究工具：把无依赖 nn_color 翻译与应用内 MNN oracle 对照；不进入正式构建。

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "panostitchkit/multiband.hpp"

namespace {

panostitchkit::DjiGainTexture makeInput(int input_index) {
  panostitchkit::DjiGainTexture texture;
  texture.width = 768;
  texture.height = 29;
  texture.pixels.resize(texture.width * texture.height);
  for (std::size_t y = 0; y < texture.height; ++y) {
    for (std::size_t x = 0; x < texture.width; ++x) {
      auto& pixel = texture.pixels[y * texture.width + x];
      for (std::size_t c = 0; c < 3; ++c) {
        const std::size_t nchw =
            (c * texture.height + y) * texture.width + x;
        pixel[c] = 0.75F * std::sin(
            static_cast<float>(nchw + input_index * 17) * 0.0137F);
      }
      pixel[3] = 1.0F;
    }
  }
  return texture;
}

void printStats(const char* name,
                const panostitchkit::DjiGainTexture& texture) {
  float minimum = std::numeric_limits<float>::infinity();
  float maximum = -std::numeric_limits<float>::infinity();
  double sum = 0.0;
  for (const auto& pixel : texture.pixels) {
    for (std::size_t c = 0; c < 3; ++c) {
      minimum = std::min(minimum, pixel[c]);
      maximum = std::max(maximum, pixel[c]);
      sum += pixel[c];
    }
  }
  const std::size_t count = texture.pixels.size() * 3;
  std::cout << name << " min=" << minimum << " max=" << maximum
            << " mean=" << sum / count << " row0={";
  for (std::size_t x = 0; x < 24; ++x) {
    if (x != 0) std::cout << ',';
    std::cout << texture.pixels[x][0];
  }
  std::cout << "}\n";
}

void writeNchw(const std::string& path,
               const panostitchkit::DjiGainTexture& texture) {
  std::ofstream output(path, std::ios::binary);
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::size_t y = 0; y < texture.height; ++y) {
      for (std::size_t x = 0; x < texture.width; ++x) {
        const float value = texture.pixels[y * texture.width + x][c];
        output.write(reinterpret_cast<const char*>(&value), sizeof(value));
      }
    }
  }
}

void compareNchw(const char* name,
                 const std::string& path,
                 const panostitchkit::DjiGainTexture& texture) {
  std::ifstream input(path, std::ios::binary);
  std::vector<float> reference(texture.width * texture.height * 3);
  input.read(reinterpret_cast<char*>(reference.data()),
             static_cast<std::streamsize>(reference.size() * sizeof(float)));
  if (!input) {
    std::cerr << "cannot read reference " << path << '\n';
    return;
  }
  double absolute_sum = 0.0;
  double square_sum = 0.0;
  float maximum = 0.0F;
  std::size_t over_1e5 = 0;
  std::size_t index = 0;
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::size_t y = 0; y < texture.height; ++y) {
      for (std::size_t x = 0; x < texture.width; ++x, ++index) {
        const float value = texture.pixels[y * texture.width + x][c];
        const float difference = std::abs(value - reference[index]);
        maximum = std::max(maximum, difference);
        absolute_sum += difference;
        square_sum += static_cast<double>(difference) * difference;
        if (difference > 1.0e-5F) ++over_1e5;
      }
    }
  }
  std::cout << name << " oracle max_abs=" << maximum
            << " mean_abs=" << absolute_sum / reference.size()
            << " rms=" << std::sqrt(square_sum / reference.size())
            << " over_1e-5=" << over_1e5 << '/' << reference.size() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  auto result = panostitchkit::runDjiNnColorModel(makeInput(0), makeInput(1));
  if (!result.ok()) {
    std::cerr << result.status().message << '\n';
    return 1;
  }
  printStats("upper", result.value().upper_residual);
  printStats("lower", result.value().lower_residual);
  if (argc > 1) {
    writeNchw(std::string(argv[1]) + "_up.bin",
              result.value().upper_residual);
    writeNchw(std::string(argv[1]) + "_dn.bin",
              result.value().lower_residual);
  }
  if (argc > 2) {
    compareNchw("upper", std::string(argv[2]) + "_up.bin",
                result.value().upper_residual);
    compareNchw("lower", std::string(argv[2]) + "_dn.bin",
                result.value().lower_residual);
  }
  return 0;
}

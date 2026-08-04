// 研究专用：访问 flow.cpp 内部 PIS 阶段。
//
// 该翻译单元刻意直接包含实现，以便逆向流程把中间稀疏 patch flow 与
// tools/research_pis_oracle.cpp 对照；它不进入任何正式交付构建。

#include "../src/flow.cpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void printSparse(const char* name, const panostitchkit::SparseFlow& flow) {
  std::cout << name << " grid=" << flow.width << 'x' << flow.height << '\n';
  for (std::size_t y = 0; y < flow.height; ++y) {
    for (std::size_t x = 0; x < flow.width; ++x) {
      const std::size_t index = y * flow.width + x;
      std::cout << '(' << flow.horizontal[index] << ',' << flow.vertical[index]
                << ") ";
    }
    std::cout << '\n';
  }
}

panostitchkit::SparseFlow directDescent(
    const panostitchkit::GrayMask& source,
    const panostitchkit::GrayMask& target,
    const panostitchkit::Plane& gradient_x,
    const panostitchkit::Plane& gradient_y,
    const std::vector<panostitchkit::PatchTensor>& tensors,
    std::size_t patch_width,
    std::size_t patch_height,
    float start_vertical,
    bool run_discrete_search) {
  using namespace panostitchkit;
  SparseFlow output(patch_width, patch_height);
  constexpr std::array<float, 4> candidates = {-0.2f, 0.2f, 0.5f, 0.8f};
  for (std::size_t y = 0; y < patch_height; ++y) {
    for (std::size_t x = 0; x < patch_width; ++x) {
      const std::size_t index = y * patch_width + x;
      float horizontal = 0.0f;
      float vertical = start_vertical;
      float error = evaluatePatch(source, target, gradient_x, gradient_y,
                                  tensors[index], x, y, horizontal, vertical)
                        .error;
      if (run_discrete_search) {
        for (float candidate_vertical : candidates) {
          const PatchStatistics candidate = evaluatePatch(
              source, target, gradient_x, gradient_y, tensors[index], x, y,
              0.0f, candidate_vertical);
          if (candidate.valid && candidate.error + 10.0f < error) {
            horizontal = 0.0f;
            vertical = candidate_vertical;
            error = candidate.error;
          }
        }
      }
      const auto refined = descendPatch(source, target, gradient_x, gradient_y,
                                        tensors[index], x, y, horizontal,
                                        vertical, 1, 0);
      output.horizontal[index] = refined.first;
      output.vertical[index] = refined.second;
    }
  }
  return output;
}

panostitchkit::SparseFlow forwardGuess(
    const panostitchkit::GrayMask& source,
    const panostitchkit::GrayMask& target,
    const panostitchkit::Plane& gradient_x,
    const panostitchkit::Plane& gradient_y,
    const std::vector<panostitchkit::PatchTensor>& tensors,
    std::size_t patch_width,
    std::size_t patch_height,
    bool run_descent,
    int scale) {
  using namespace panostitchkit;
  SparseFlow output(patch_width, patch_height);
  std::vector<float> candidates;
  if (scale == 0) {
    candidates = {-0.2f, 0.2f, 0.5f, 0.8f};
  } else if (scale == 1) {
    candidates = {-0.4f, 0.5f, 1.0f, 1.5f, 2.0f};
  }
  const float horizontal_limit = std::ldexp(0.2f, scale);
  for (std::size_t x = 0; x < patch_width; ++x) {
    for (std::size_t y = 0; y < patch_height; ++y) {
      const std::size_t index = y * patch_width + x;
      float horizontal = 0.0f;
      float vertical = 0.0f;
      float error = evaluatePatch(source, target, gradient_x, gradient_y,
                                  tensors[index], x, y, horizontal, vertical)
                        .error;
      for (float candidate_vertical : candidates) {
        const PatchStatistics candidate = evaluatePatch(
            source, target, gradient_x, gradient_y, tensors[index], x, y,
            0.0f, candidate_vertical);
        if (candidate.valid && candidate.error + 10.0f < error) {
          horizontal = 0.0f;
          vertical = candidate_vertical;
          error = candidate.error;
        }
      }

      std::vector<float> weights{1.0f / std::max(1.0f, error)};
      std::vector<float> horizontal_values{horizontal};
      std::vector<float> vertical_values{vertical};
      const auto consider = [&](float candidate_horizontal,
                                float candidate_vertical) {
        if (std::abs(candidate_horizontal) > horizontal_limit) return;
        const PatchStatistics candidate = evaluatePatch(
            source, target, gradient_x, gradient_y, tensors[index], x, y,
            candidate_horizontal, candidate_vertical);
        if (!candidate.valid) return;
        const float difference = candidate.error - error;
        if (difference > 20.0f && difference > error * 0.2f) return;
        const float weight = 1.0f / std::max(1.0f, candidate.error);
        if (error - candidate.error >= error * 0.2f) {
          weights.clear();
          horizontal_values.clear();
          vertical_values.clear();
          error = candidate.error;
        }
        weights.push_back(weight);
        horizontal_values.push_back(candidate_horizontal);
        vertical_values.push_back(candidate_vertical);
      };
      if (x > 0) {
        const std::size_t left = y * patch_width + x - 1;
        consider(output.horizontal[left], output.vertical[left]);
      }
      if (y > 0) {
        const std::size_t top = (y - 1) * patch_width + x;
        consider(output.horizontal[top], output.vertical[top]);
      }
      float weight_sum = 0.0f;
      float weighted_horizontal = 0.0f;
      float weighted_vertical = 0.0f;
      for (std::size_t i = 0; i < weights.size(); ++i) {
        weight_sum += weights[i];
        weighted_horizontal += weights[i] * horizontal_values[i];
        weighted_vertical += weights[i] * vertical_values[i];
      }
      if (weight_sum >= 1.0e-5f) {
        horizontal = weighted_horizontal / weight_sum;
        vertical = weighted_vertical / weight_sum;
      }
      if (run_descent) {
        const auto refined = descendPatch(
            source, target, gradient_x, gradient_y, tensors[index], x, y,
            horizontal, vertical, 1, scale);
        horizontal = refined.first;
        vertical = refined.second;
      }
      output.horizontal[index] = horizontal;
      output.vertical[index] = vertical;
    }
  }
  return output;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace panostitchkit;
  constexpr std::size_t width = 37;
  const char* height_text = std::getenv("PIS_HEIGHT");
  const std::size_t height = height_text == nullptr
      ? 31
      : static_cast<std::size_t>(std::stoul(height_text));
  constexpr std::size_t patch_width =
      (width - kDjiPisPatchSize) / kDjiPisPatchStride + 1;
  const std::size_t patch_height =
      (height - kDjiPisPatchSize) / kDjiPisPatchStride + 1;

  GrayMask source{Plane(width, height), Plane(width, height)};
  GrayMask target{Plane(width, height), Plane(width, height)};
  std::fill(source.mask.values.begin(), source.mask.values.end(), 1.0f);
  std::fill(target.mask.values.begin(), target.mask.values.end(), 1.0f);
  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      const float wave = 42.0f * std::sin(0.31f * static_cast<float>(x)) +
                         37.0f * std::cos(0.27f * static_cast<float>(y));
      const int value = std::clamp(
          static_cast<int>(128.0f + wave +
                           static_cast<float>((x * 13 + y * 7) % 31)),
          0, 255);
      source.gray.at(x, y) = static_cast<float>(value) / 255.0f;
    }
  }
  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      const char* shift_text = std::getenv("PIS_SHIFT");
      const int shift = shift_text == nullptr ? 2 : std::atoi(shift_text);
      const char* noise_text = std::getenv("PIS_NOISE_AMPLITUDE");
      const int noise_amplitude = noise_text == nullptr
          ? (std::getenv("PIS_LOW_RELIABILITY") == nullptr ? 0 : 50)
          : std::max(0, std::atoi(noise_text));
      const std::size_t source_y = static_cast<std::size_t>(std::clamp(
          static_cast<int>(y) - shift, 0, static_cast<int>(height - 1)));
      int value = static_cast<int>(
          grayByte(source.gray.at(x, source_y)));
      if (noise_amplitude > 0) {
        const int range = noise_amplitude * 2 + 1;
        value = std::clamp(
            value +
                (static_cast<int>(x) * 29 + static_cast<int>(y) * 47 + 13) %
                    range -
                noise_amplitude,
            0, 255);
      }
      target.gray.at(x, y) = static_cast<float>(value) / 255.0f;
    }
  }

  const auto gradients = sobelGradient(source);
  const auto tensors = computePatchTensors(
      gradients.first, gradients.second, patch_width, patch_height);
  if (argc == 7 && std::string(argv[1]) == "scan-descent") {
    const std::size_t patch_x = static_cast<std::size_t>(std::stoul(argv[2]));
    const std::size_t patch_y = static_cast<std::size_t>(std::stoul(argv[3]));
    const float target_horizontal = std::stof(argv[4]);
    const float target_vertical = std::stof(argv[5]);
    const float step = std::stof(argv[6]);
    PatchTensor tensor = tensors[patch_y * patch_width + patch_x];
    std::swap(tensor.sum_x, tensor.sum_y);
    const char* direction_text = std::getenv("PIS_DIRECTION");
    const int direction = direction_text == nullptr
        ? 1
        : std::stoi(direction_text);
    float best_distance = std::numeric_limits<float>::infinity();
    float best_seed = 0.0f;
    std::pair<float, float> best_output{};
    for (float seed = -8.0f; seed <= 8.0f; seed += step) {
      const auto refined = descendPatch(
          source, target, gradients.first, gradients.second, tensor,
          patch_x, patch_y, 0.0f, seed, direction, 0);
      const float dh = refined.first - target_horizontal;
      const float dv = refined.second - target_vertical;
      const float distance = std::sqrt(dh * dh + dv * dv);
      if (distance < best_distance) {
        best_distance = distance;
        best_seed = seed;
        best_output = refined;
      }
    }
    std::cout << std::setprecision(9) << best_seed << ' '
              << best_output.first << ' ' << best_output.second << ' '
              << best_distance << '\n';
    return 0;
  }
  if (argc == 7 && std::string(argv[1]) == "descent") {
    const std::size_t patch_x = static_cast<std::size_t>(std::stoul(argv[2]));
    const std::size_t patch_y = static_cast<std::size_t>(std::stoul(argv[3]));
    const float horizontal = std::stof(argv[4]);
    const float vertical = std::stof(argv[5]);
    const int scale = std::stoi(argv[6]);
    PatchTensor tensor = tensors[patch_y * patch_width + patch_x];
    if (std::getenv("PIS_UNSWAPPED") == nullptr) {
      std::swap(tensor.sum_x, tensor.sum_y);
    }
    const char* direction_text = std::getenv("PIS_DIRECTION");
    const int direction = direction_text == nullptr
        ? 1
        : std::stoi(direction_text);
    const auto refined = descendPatch(
        source, target, gradients.first, gradients.second, tensor,
        patch_x, patch_y, horizontal, vertical, direction, scale);
    std::cout << std::setprecision(9) << refined.first << ' '
              << refined.second << '\n';
    return 0;
  }
  if (argc == 7 && std::string(argv[1]) == "newton") {
    const std::size_t patch_x = static_cast<std::size_t>(std::stoul(argv[2]));
    const std::size_t patch_y = static_cast<std::size_t>(std::stoul(argv[3]));
    const float horizontal = std::stof(argv[4]);
    const float vertical = std::stof(argv[5]);
    PatchTensor tensor = tensors[patch_y * patch_width + patch_x];
    if (std::getenv("PIS_UNSWAPPED") == nullptr) {
      std::swap(tensor.sum_x, tensor.sum_y);
    }
    const PatchStatistics statistics = evaluatePatch(
        source, target, gradients.first, gradients.second, tensor,
        patch_x, patch_y, horizontal, vertical);
    const float determinant = std::max(
        kDeterminantEpsilon,
        tensor.xx * tensor.yy - tensor.xy * tensor.xy);
    const float inverse_xx = tensor.yy / determinant;
    const float inverse_xy = -tensor.xy / determinant;
    const float inverse_yy = tensor.xx / determinant;
    const float next_horizontal = horizontal -
        statistics.gradient_x * inverse_xx -
        statistics.gradient_y * inverse_xy;
    const float next_vertical = vertical -
        statistics.gradient_x * inverse_xy -
        statistics.gradient_y * inverse_yy;
    std::cout << std::setprecision(9) << next_horizontal << ' '
              << next_vertical << ' ' << statistics.error << '\n';
    return 0;
  }
  if (argc == 6 && std::string(argv[1]) == "point") {
    const std::size_t patch_x = static_cast<std::size_t>(std::stoul(argv[2]));
    const std::size_t patch_y = static_cast<std::size_t>(std::stoul(argv[3]));
    const float horizontal = std::stof(argv[4]);
    const float vertical = std::stof(argv[5]);
    const PatchStatistics statistics = evaluatePatch(
        source, target, gradients.first, gradients.second,
        tensors[patch_y * patch_width + patch_x], patch_x, patch_y,
        horizontal, vertical);
    std::cout << std::setprecision(9) << statistics.error << ' '
              << statistics.gradient_x << ' ' << statistics.gradient_y
              << '\n';
    return 0;
  }
  if (std::getenv("PIS_TENSORS") != nullptr) {
    std::cout << std::setprecision(9);
    for (std::size_t x = 0; x < patch_width; ++x) {
      const PatchTensor& tensor = tensors[x];
      const PatchStatistics statistics = evaluatePatch(
          source, target, gradients.first, gradients.second, tensor, x, 0,
          0.0f, 0.8f);
      const float determinant = tensor.xx * tensor.yy - tensor.xy * tensor.xy;
      const float next_h = -(statistics.gradient_x * tensor.yy -
                             statistics.gradient_y * tensor.xy) /
                           determinant;
      const float next_v = 0.8f -
          (statistics.gradient_y * tensor.xx -
           statistics.gradient_x * tensor.xy) / determinant;
      const float swapped_h = -(statistics.gradient_y * tensor.yy -
                                statistics.gradient_x * tensor.xy) /
                              determinant;
      const float swapped_v = 0.8f -
          (statistics.gradient_x * tensor.xx -
           statistics.gradient_y * tensor.xy) / determinant;
      std::cout << "patch=" << x << ",0 tensor=" << tensor.xx << ','
                << tensor.yy << ',' << tensor.xy << " residual="
                << statistics.gradient_x << ',' << statistics.gradient_y
                << " next=" << next_h << ',' << next_v << " swapped="
                << swapped_h << ',' << swapped_v << '\n';
    }
    return 0;
  }
  constexpr std::array<float, 19> candidate_vertical = {
      -8.0f, -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f,
      -0.8f, -0.5f, -0.4f, -0.2f, 0.0f, 0.2f, 0.5f,
      0.8f,  1.0f,  1.5f,  2.0f,  8.0f};
  if (std::getenv("PIS_SCORES") != nullptr) {
    std::cout << std::setprecision(9);
    for (std::size_t patch_y = 0; patch_y < patch_height; ++patch_y) {
      for (std::size_t patch_x = 0; patch_x < patch_width; ++patch_x) {
        const PatchTensor& tensor =
            tensors[patch_y * patch_width + patch_x];
        std::cout << "patch=" << patch_x << ',' << patch_y;
        for (float flow_y : candidate_vertical) {
          const PatchStatistics statistics = evaluatePatch(
              source, target, gradients.first, gradients.second, tensor,
              patch_x, patch_y, 0.0f, flow_y);
          std::cout << ' ' << flow_y << ':' << statistics.error << ':'
                    << statistics.gradient_x << ':'
                    << statistics.gradient_y;
        }
        std::cout << '\n';
      }
    }
    return 0;
  }
  DenseFlow initial{Plane(width, height), Plane(width, height)};
  if (std::getenv("PIS_INITIAL_PATTERN") != nullptr) {
    for (std::size_t y = 0; y < height; ++y) {
      for (std::size_t x = 0; x < width; ++x) {
        initial.horizontal.at(x, y) =
            0.025f + 0.0075f * static_cast<float>(x % 17) -
            0.0025f * static_cast<float>(y % 5);
        initial.vertical.at(x, y) =
            0.15f + 0.0175f * static_cast<float>(y % 19) +
            0.005f * static_cast<float>(x % 7);
      }
    }
  }
  if (std::getenv("PIS_GUESS") != nullptr) {
    const char* scale_text = std::getenv("PIS_GUESS_SCALE");
    const int guess_scale = scale_text == nullptr ? 0 : std::atoi(scale_text);
    const char* direction_text = std::getenv("PIS_DIRECTION");
    const int guess_direction = direction_text == nullptr
        ? 1
        : std::atoi(direction_text);
    std::cout << std::setprecision(9);
    std::vector<ForwardPatchTrace> product_trace;
    SparseFlow product = productForwardSearch(
        source, target, gradients.first, gradients.second, tensors, initial,
        patch_width, patch_height, guess_direction, guess_scale,
        &product_trace);
    printSparse("product-forward", product);
    if (std::getenv("PIS_BWD") != nullptr) {
      productBackwardSearch(source, target, gradients.first, gradients.second,
                            tensors, guess_direction, guess_scale, &product);
      printSparse("product-bwd", product);
    }
    if (std::getenv("PIS_TRACE") != nullptr) {
      for (const ForwardPatchTrace& entry : product_trace) {
        std::cout << "trace=" << entry.patch_x << ',' << entry.patch_y
                  << " initial=" << entry.initial_horizontal << ','
                  << entry.initial_vertical << ',' << entry.initial_error
                  << " searched=" << entry.searched_horizontal << ','
                  << entry.searched_vertical << ',' << entry.searched_error
                  << " weighted=" << entry.weighted_horizontal << ','
                  << entry.weighted_vertical
                  << " output=" << entry.output_horizontal << ','
                  << entry.output_vertical << '\n';
      }
    }
    printSparse("guess", forwardGuess(source, target, gradients.first,
                                      gradients.second, tensors, patch_width,
                                      patch_height, true, guess_scale));
    printSparse("guess-no-descent",
                forwardGuess(source, target, gradients.first,
                             gradients.second, tensors, patch_width,
                             patch_height, false, guess_scale));
    auto swapped_tensors = tensors;
    for (PatchTensor& tensor : swapped_tensors) {
      std::swap(tensor.sum_x, tensor.sum_y);
    }
    printSparse("guess-swapped",
                forwardGuess(source, target, gradients.first,
                             gradients.second, swapped_tensors, patch_width,
                             patch_height, true, guess_scale));
    return 0;
  }
  if (std::getenv("PIS_DIRECT") != nullptr) {
    printSparse("zero", directDescent(source, target, gradients.first,
                                      gradients.second, tensors, patch_width,
                                      patch_height, 0.0f, false));
    printSparse("point8", directDescent(source, target, gradients.first,
                                        gradients.second, tensors,
                                        patch_width, patch_height, 0.8f,
                                        false));
    printSparse("discrete", directDescent(source, target, gradients.first,
                                          gradients.second, tensors,
                                          patch_width, patch_height, 0.0f,
                                          true));
    return 0;
  }
  const char* scale_text = std::getenv("PIS_GUESS_SCALE");
  const int scale = scale_text == nullptr ? 0 : std::atoi(scale_text);
  const char* direction_text = std::getenv("PIS_DIRECTION");
  const int direction = direction_text == nullptr
      ? 1
      : std::atoi(direction_text);
  SparseFlow sparse = productForwardSearch(
      source, target, gradients.first, gradients.second, tensors, initial,
      patch_width, patch_height, direction, scale);
  std::cout << std::setprecision(9);
  printSparse("product-forward", sparse);
  if (std::getenv("PIS_BWD") != nullptr) {
    productBackwardSearch(source, target, gradients.first, gradients.second,
                          tensors, direction, scale, &sparse);
    printSparse("product-bwd", sparse);
  }
  return 0;
}

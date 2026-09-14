#include "../src/flow_resample.hpp"
#include <cstdio>
#include <string>
using namespace pano::recipes::highprecision;
#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x)) {                                                                \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                     \
      return 1;                                                                \
    }                                                                          \
  } while (0)
std::vector<std::uint8_t> bytes(const std::string &s) {
  return {s.begin(), s.end()};
}
int main() {
  const std::vector<std::uint8_t> binary = {0, 255, 1, 2};
  auto untouched = rewriteLargeFlowResamples(binary);
  REQUIRE(untouched && untouched.value() == binary);
  std::string source = "program(1.0)\nfunc main<ios17>\n";
  for (int i = 0; i < 8; ++i) {
    const auto n = std::to_string(i);
    source += "tensor<fp16, [1152, 1, 12, 96]> image" + n + " = input();\n";
    source += "tensor<fp16, [1152, 1, 9, 9]> result" + n +
              " = resample(coordinates = grid" + n + ", x = image" + n + ");\n";
  }
  auto result = rewriteLargeFlowResamples(bytes(source));
  REQUIRE(result);
  std::string generated(result.value().begin(), result.value().end());
  REQUIRE(generated.find("PSK_") == std::string::npos);
  for (int i = 0; i < 8; ++i)
    REQUIRE(generated.find("psk_gather_" + std::to_string(i) + "_") !=
            std::string::npos);
  REQUIRE(!rewriteLargeFlowResamples(
      bytes(source + "tensor<fp16, [1152, 1, 9, 9]> extra = "
                     "resample(coordinates = grid0, x = image0);\n")));
  auto bad = source;
  bad.replace(bad.find("ios17"), 5, "ios16");
  REQUIRE(!rewriteLargeFlowResamples(bytes(bad)));
  bad = source;
  bad.replace(bad.find("12, 96"), 6, "12, 95");
  REQUIRE(!rewriteLargeFlowResamples(bytes(bad)));
  REQUIRE(
      !rewriteLargeFlowResamples(bytes("program(1.0)\nfunc main<ios17>\n")));
  return 0;
}

#include "flow_resample.hpp"
#include <regex>
#include <sstream>
#include <string_view>
namespace pano::recipes::highprecision {
namespace {
constexpr const char *replacement =
#include "flow_resample_mil.inc"
    ;
void replaceAll(std::string &text, std::string_view from, std::string_view to) {
  std::size_t at = 0;
  while ((at = text.find(from, at)) != std::string::npos) {
    text.replace(at, from.size(), to);
    at += to.size();
  }
}
} // namespace
Result<std::vector<std::uint8_t>>
rewriteLargeFlowResamples(std::vector<std::uint8_t> decoded) {
  const std::string_view view(reinterpret_cast<const char *>(decoded.data()),
                              decoded.size());
  if (!view.starts_with("program(1.0)"))
    return decoded;
  if (view.find("func main<ios17>") == std::string_view::npos ||
      view.find("PSK_PREFIX_") != std::string_view::npos)
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     "Unexpected NNFlow MIL opset");
  std::string original(view), rewritten, line;
  std::istringstream input(original);
  const std::regex name(R"(\]> (\w+) = resample)");
  const std::regex coordinates(R"(coordinates = (\w+))");
  const std::regex image(R"(, x = (\w+)\))");
  unsigned count = 0;
  while (std::getline(input, line)) {
    if (line.find(" = resample(") != std::string::npos &&
        line.find("tensor<fp16, [1152, 1, 9, 9]>") != std::string::npos) {
      std::smatch n, c, i;
      if (!std::regex_search(line, n, name) ||
          !std::regex_search(line, c, coordinates) ||
          !std::regex_search(line, i, image) ||
          original.find("tensor<fp16, [1152, 1, 12, 96]> " + i[1].str() +
                        " =") == std::string::npos)
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "Unexpected correlation resample shape");
      std::string block(replacement);
      replaceAll(block, "PSK_PREFIX_",
                 "psk_gather_" + std::to_string(count) + "_");
      replaceAll(block, "PSK_IMAGE", i[1].str());
      replaceAll(block, "PSK_COORDINATES", c[1].str());
      replaceAll(block, "PSK_OUTPUT", n[1].str());
      rewritten += block;
      rewritten += '\n';
      ++count;
    } else {
      rewritten += line;
      rewritten += '\n';
    }
  }
  if (count != 8)
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     "Expected eight large NNFlow resamples");
  return std::vector<std::uint8_t>(rewritten.begin(), rewritten.end());
}
} // namespace pano::recipes::highprecision

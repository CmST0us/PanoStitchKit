// 模型迁移研究使用的小型无 schema FlatBuffer 浏览器。
// 本工具不会链接进 PanoStitchKit。

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

class Buffer {
 public:
  explicit Buffer(const char* path) {
    std::ifstream input(path, std::ios::binary);
    bytes_ = std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input),
                                       std::istreambuf_iterator<char>());
  }

  std::size_t size() const { return bytes_.size(); }
  bool contains(std::size_t offset, std::size_t count) const {
    return offset <= bytes_.size() && count <= bytes_.size() - offset;
  }
  std::uint8_t u8(std::size_t offset) const {
    return contains(offset, 1) ? bytes_[offset] : 0;
  }
  std::uint16_t u16(std::size_t offset) const {
    return static_cast<std::uint16_t>(u8(offset)) |
           (static_cast<std::uint16_t>(u8(offset + 1)) << 8);
  }
  std::uint32_t u32(std::size_t offset) const {
    return static_cast<std::uint32_t>(u16(offset)) |
           (static_cast<std::uint32_t>(u16(offset + 2)) << 16);
  }
  std::int32_t i32(std::size_t offset) const {
    return static_cast<std::int32_t>(u32(offset));
  }
  float f32(std::size_t offset) const {
    const auto bits = u32(offset);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
  std::size_t indirect(std::size_t offset) const {
    return offset + static_cast<std::size_t>(u32(offset));
  }

  bool isTable(std::size_t table) const {
    if (!contains(table, 4)) return false;
    const std::int32_t back = i32(table);
    if (back == 0) return false;
    const std::int64_t vtable_signed =
        static_cast<std::int64_t>(table) - static_cast<std::int64_t>(back);
    if (vtable_signed < 0 ||
        vtable_signed > static_cast<std::int64_t>(size())) {
      return false;
    }
    const std::size_t vtable = static_cast<std::size_t>(vtable_signed);
    if (!contains(vtable, 4)) return false;
    const std::uint16_t vtable_size = u16(vtable);
    const std::uint16_t object_size = u16(vtable + 2);
    return vtable_size >= 4 && (vtable_size & 1u) == 0 &&
           vtable_size <= 256 && object_size >= 4 && object_size <= 4096 &&
           contains(vtable, vtable_size) && contains(table, object_size);
  }

  std::string stringAt(std::size_t offset) const {
    if (!contains(offset, 4)) return {};
    const std::size_t length = u32(offset);
    if (length > 4096 || !contains(offset + 4, length + 1) ||
        u8(offset + 4 + length) != 0) {
      return {};
    }
    std::string value;
    value.reserve(length);
    for (std::size_t i = 0; i < length; ++i) {
      const auto c = u8(offset + 4 + i);
      if (c < 0x20 || c > 0x7e) return {};
      value.push_back(static_cast<char>(c));
    }
    return value;
  }

  std::size_t tableFieldCount(std::size_t table) const {
    const auto vtable = static_cast<std::size_t>(
        static_cast<std::int64_t>(table) - i32(table));
    return (u16(vtable) - 4) / 2;
  }
  std::size_t tableFieldAddress(std::size_t table, std::size_t field) const {
    const auto vtable = static_cast<std::size_t>(
        static_cast<std::int64_t>(table) - i32(table));
    if (field >= tableFieldCount(table)) return 0;
    const auto relative = u16(vtable + 4 + 2 * field);
    return relative == 0 ? 0 : table + relative;
  }

 private:
  std::vector<std::uint8_t> bytes_;
};

std::string hex(std::size_t value) {
  std::ostringstream output;
  output << "0x" << std::hex << value;
  return output.str();
}

void describeTarget(const Buffer& buffer, std::size_t target) {
  if (target >= buffer.size()) {
    std::cout << " out-of-range";
    return;
  }
  const auto string = buffer.stringAt(target);
  if (!string.empty()) {
    std::cout << " string=\"" << string << '"';
    return;
  }
  if (buffer.isTable(target)) {
    std::cout << " table(fields=" << buffer.tableFieldCount(target) << ')';
    return;
  }
  if (!buffer.contains(target, 4)) return;
  const std::size_t count = buffer.u32(target);
  if (count > 100000 || !buffer.contains(target + 4, count * 4)) return;
  std::cout << " vector4(count=" << count << ')';
  if (count == 0) return;
  const std::size_t preview_count = std::min<std::size_t>(count, 5);
  std::cout << " {";
  for (std::size_t i = 0; i < preview_count; ++i) {
    if (i != 0) std::cout << ", ";
    const std::size_t item = target + 4 + 4 * i;
    const std::size_t pointed = buffer.indirect(item);
    std::cout << buffer.u32(item);
    const auto item_string = buffer.stringAt(pointed);
    if (!item_string.empty()) {
      std::cout << "->\"" << item_string << '"';
    } else if (buffer.isTable(pointed)) {
      std::cout << "->table(" << buffer.tableFieldCount(pointed) << ')';
    }
  }
  if (count > preview_count) std::cout << ", ...";
  std::cout << '}';
}

void printTable(const Buffer& buffer, std::size_t table, const char* prefix) {
  if (!buffer.isTable(table)) {
    std::cout << prefix << hex(table) << " is not a table\n";
    return;
  }
  std::cout << prefix << "table " << hex(table) << " fields="
            << buffer.tableFieldCount(table) << '\n';
  for (std::size_t i = 0; i < buffer.tableFieldCount(table); ++i) {
    const auto address = buffer.tableFieldAddress(table, i);
    std::cout << prefix << "  f" << i << ": ";
    if (address == 0) {
      std::cout << "<default>\n";
      continue;
    }
    const auto raw = buffer.u32(address);
    std::cout << "@" << hex(address) << " raw=" << raw;
    const auto target = buffer.indirect(address);
    std::cout << " target=" << hex(target);
    describeTarget(buffer, target);
    std::cout << '\n';
  }
}

void printTableVector(const Buffer& buffer, std::size_t vector,
                      std::size_t limit) {
  if (!buffer.contains(vector, 4)) return;
  const auto count = static_cast<std::size_t>(buffer.u32(vector));
  std::cout << "table vector " << hex(vector) << " count=" << count << '\n';
  for (std::size_t i = 0; i < std::min(count, limit); ++i) {
    const auto item = vector + 4 + 4 * i;
    const auto table = buffer.indirect(item);
    std::cout << "item " << i << " from " << hex(item) << '\n';
    printTable(buffer, table, "  ");
  }
}

std::size_t fieldTarget(const Buffer& buffer, std::size_t table,
                        std::size_t field) {
  const auto address = buffer.tableFieldAddress(table, field);
  return address == 0 ? 0 : buffer.indirect(address);
}

void printIntVector(const Buffer& buffer, std::size_t vector) {
  if (vector == 0 || !buffer.contains(vector, 4)) {
    std::cout << "[]";
    return;
  }
  const auto count = buffer.u32(vector);
  std::cout << '[';
  for (std::size_t i = 0; i < count; ++i) {
    if (i != 0) std::cout << ',';
    std::cout << buffer.i32(vector + 4 + i * 4);
  }
  std::cout << ']';
}

void printOps(const Buffer& buffer, const std::string& filter,
              bool include_parameters = true) {
  const auto root = buffer.indirect(0);
  const auto ops = fieldTarget(buffer, root, 3);
  const auto count = buffer.u32(ops);
  for (std::size_t i = 0; i < count; ++i) {
    const auto op = buffer.indirect(ops + 4 + i * 4);
    if (!buffer.isTable(op)) continue;
    const auto name = buffer.stringAt(fieldTarget(buffer, op, 3));
    if (!filter.empty() && name.find(filter) == std::string::npos) continue;
    const auto main_address = buffer.tableFieldAddress(op, 1);
    const auto type_address = buffer.tableFieldAddress(op, 5);
    std::cout << "op " << i << " name=\"" << name << "\" main_type="
              << (main_address ? static_cast<int>(buffer.u8(main_address)) : 0)
              << " type="
              << (type_address ? static_cast<int>(buffer.u8(type_address)) : 0)
              << " inputs=";
    printIntVector(buffer, fieldTarget(buffer, op, 0));
    std::cout << " outputs=";
    printIntVector(buffer, fieldTarget(buffer, op, 4));
    const auto parameter = fieldTarget(buffer, op, 2);
    std::cout << " parameter=" << hex(parameter) << '\n';
    if (include_parameters && parameter != 0) {
      printTable(buffer, parameter, "    ");
    }
  }
}

std::int32_t tableI32(const Buffer& buffer, std::size_t table,
                      std::size_t field, std::int32_t default_value) {
  const auto address = buffer.tableFieldAddress(table, field);
  return address == 0 ? default_value : buffer.i32(address);
}

bool tableBool(const Buffer& buffer, std::size_t table, std::size_t field,
               bool default_value = false) {
  const auto address = buffer.tableFieldAddress(table, field);
  return address == 0 ? default_value : buffer.u8(address) != 0;
}

struct ExtractedConv {
  std::size_t op_index = 0;
  std::string name;
  std::size_t weight_vector = 0;
  std::size_t bias_vector = 0;
  std::size_t weight_offset = 0;
  std::size_t bias_offset = 0;
  std::int32_t input_count = 0;
  std::int32_t output_count = 0;
  std::int32_t kernel_x = 1;
  std::int32_t kernel_y = 1;
  std::int32_t pad_x = 0;
  std::int32_t pad_y = 0;
  std::int32_t stride_x = 1;
  std::int32_t stride_y = 1;
  std::int32_t dilate_x = 1;
  std::int32_t dilate_y = 1;
  std::int32_t group = 1;
  bool relu = false;
  bool relu6 = false;
};

bool generateNnColorData(const Buffer& buffer, const char* output_path) {
  const auto root = buffer.indirect(0);
  const auto ops = fieldTarget(buffer, root, 3);
  const auto count = buffer.u32(ops);
  std::vector<ExtractedConv> convs;
  std::size_t parameter_count = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto op = buffer.indirect(ops + 4 + i * 4);
    if (!buffer.isTable(op)) continue;
    const auto type_address = buffer.tableFieldAddress(op, 5);
    const int type = type_address ? buffer.u8(type_address) : 0;
    if (type != 12 && type != 13) continue;
    const auto parameter = fieldTarget(buffer, op, 2);
    const auto common = fieldTarget(buffer, parameter, 0);
    const auto weights = fieldTarget(buffer, parameter, 1);
    const auto bias = fieldTarget(buffer, parameter, 2);
    if (!buffer.isTable(common) || weights == 0 || bias == 0) return false;
    ExtractedConv conv;
    conv.op_index = i;
    conv.name = buffer.stringAt(fieldTarget(buffer, op, 3));
    conv.weight_vector = weights;
    conv.bias_vector = bias;
    conv.weight_offset = parameter_count;
    parameter_count += buffer.u32(weights);
    conv.bias_offset = parameter_count;
    parameter_count += buffer.u32(bias);
    conv.pad_x = tableI32(buffer, common, 0, 0);
    conv.pad_y = tableI32(buffer, common, 1, 0);
    conv.kernel_x = tableI32(buffer, common, 2, 1);
    conv.kernel_y = tableI32(buffer, common, 3, 1);
    conv.stride_x = tableI32(buffer, common, 4, 1);
    conv.stride_y = tableI32(buffer, common, 5, 1);
    conv.dilate_x = tableI32(buffer, common, 6, 1);
    conv.dilate_y = tableI32(buffer, common, 7, 1);
    conv.group = tableI32(buffer, common, 9, 1);
    conv.output_count = tableI32(buffer, common, 10, 0);
    conv.input_count = tableI32(buffer, common, 11, 0);
    conv.relu = tableBool(buffer, common, 12);
    conv.relu6 = tableBool(buffer, common, 13);
    convs.push_back(std::move(conv));
  }

  std::ofstream output(output_path, std::ios::binary);
  if (!output) return false;
  output << "// 由 tools/research_flatbuffer.cpp 从本机安装的 DJI NN-color 模型生成。\n"
            "// 请勿手工编辑。\n\n";
  output << "static constexpr std::uint32_t kNnColorParameterBits[] = {\n";
  std::size_t written = 0;
  for (const auto& conv : convs) {
    for (const auto vector : {conv.weight_vector, conv.bias_vector}) {
      const auto vector_count = buffer.u32(vector);
      for (std::size_t i = 0; i < vector_count; ++i) {
        if ((written % 8) == 0) output << "    ";
        output << "0x" << std::hex << std::setw(8) << std::setfill('0')
               << buffer.u32(vector + 4 + i * 4) << "u,";
        ++written;
        if ((written % 8) == 0) output << '\n';
        else output << ' ';
      }
    }
  }
  if ((written % 8) != 0) output << '\n';
  output << "};\n\n";
  output << "static constexpr NnColorEmbeddedConv kNnColorConvs[] = {\n";
  for (const auto& conv : convs) {
    output << "    {" << std::dec << conv.weight_offset << ", "
           << buffer.u32(conv.weight_vector) << ", " << conv.bias_offset
           << ", " << buffer.u32(conv.bias_vector) << ", "
           << conv.input_count << ", " << conv.output_count << ", "
           << conv.kernel_x << ", " << conv.kernel_y << ", " << conv.pad_x
           << ", " << conv.pad_y << ", " << conv.group << ", "
           << (conv.relu ? "true" : "false") << ", "
           << (conv.relu6 ? "true" : "false") << "}, // op "
           << conv.op_index << ' ' << conv.name << '\n';
  }
  output << "};\n";
  std::cerr << "generated " << convs.size() << " convs and " << std::dec
            << parameter_count << " float parameters\n";
  return static_cast<bool>(output);
}

bool generatePisFlowAiData(const Buffer& buffer, const char* output_path) {
  const auto root = buffer.indirect(0);
  const auto ops = fieldTarget(buffer, root, 3);
  const auto count = buffer.u32(ops);
  std::vector<ExtractedConv> convs;
  std::size_t parameter_count = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto op = buffer.indirect(ops + 4 + i * 4);
    if (!buffer.isTable(op)) continue;
    const auto type_address = buffer.tableFieldAddress(op, 5);
    const int type = type_address ? buffer.u8(type_address) : 0;
    if (type != 12 && type != 13) continue;
    const auto parameter = fieldTarget(buffer, op, 2);
    const auto common = fieldTarget(buffer, parameter, 0);
    const auto weights = fieldTarget(buffer, parameter, 1);
    const auto bias = fieldTarget(buffer, parameter, 2);
    if (!buffer.isTable(common) || weights == 0 || bias == 0) return false;

    ExtractedConv conv;
    conv.op_index = i;
    conv.name = buffer.stringAt(fieldTarget(buffer, op, 3));
    conv.weight_vector = weights;
    conv.bias_vector = bias;
    conv.weight_offset = parameter_count;
    parameter_count += buffer.u32(weights);
    conv.bias_offset = parameter_count;
    parameter_count += buffer.u32(bias);
    conv.pad_x = tableI32(buffer, common, 0, 0);
    conv.pad_y = tableI32(buffer, common, 1, 0);
    conv.kernel_x = tableI32(buffer, common, 2, 1);
    conv.kernel_y = tableI32(buffer, common, 3, 1);
    conv.stride_x = tableI32(buffer, common, 4, 1);
    conv.stride_y = tableI32(buffer, common, 5, 1);
    conv.dilate_x = tableI32(buffer, common, 6, 1);
    conv.dilate_y = tableI32(buffer, common, 7, 1);
    conv.group = tableI32(buffer, common, 9, 1);
    conv.output_count = tableI32(buffer, common, 10, 0);
    conv.input_count = tableI32(buffer, common, 11, 0);
    conv.relu = tableBool(buffer, common, 12);
    conv.relu6 = tableBool(buffer, common, 13);
    convs.push_back(std::move(conv));
  }

  std::ofstream output(output_path, std::ios::binary);
  if (!output) return false;
  output << "// 由 tools/research_flatbuffer.cpp 从本机安装的 DJI PISFlowAi 模型生成。\n"
            "// 请勿手工编辑。\n\n";
  output << "static constexpr std::uint32_t kPisFlowAiParameterBits[] = {\n";
  std::size_t written = 0;
  for (const auto& conv : convs) {
    for (const auto vector : {conv.weight_vector, conv.bias_vector}) {
      const auto vector_count = buffer.u32(vector);
      for (std::size_t i = 0; i < vector_count; ++i) {
        if ((written % 8) == 0) output << "    ";
        output << "0x" << std::hex << std::setw(8) << std::setfill('0')
               << buffer.u32(vector + 4 + i * 4) << "u,";
        ++written;
        if ((written % 8) == 0) output << '\n';
        else output << ' ';
      }
    }
  }
  if ((written % 8) != 0) output << '\n';
  output << "};\n\n";
  output << "static constexpr PisFlowAiEmbeddedConv kPisFlowAiConvs[] = {\n";
  for (const auto& conv : convs) {
    output << "    {" << std::dec << conv.op_index << ", "
           << conv.weight_offset << ", " << buffer.u32(conv.weight_vector)
           << ", " << conv.bias_offset << ", "
           << buffer.u32(conv.bias_vector) << ", " << conv.input_count
           << ", " << conv.output_count << ", " << conv.kernel_x << ", "
           << conv.kernel_y << ", " << conv.pad_x << ", " << conv.pad_y
           << ", " << conv.stride_x << ", " << conv.stride_y << ", "
           << conv.dilate_x << ", " << conv.dilate_y << ", " << conv.group
           << ", " << (conv.relu ? "true" : "false") << ", "
           << (conv.relu6 ? "true" : "false") << "}, // op "
           << conv.op_index << ' ' << conv.name << '\n';
  }
  output << "};\n";
  std::cerr << "generated " << convs.size() << " convs and " << std::dec
            << parameter_count << " float parameters\n";
  return static_cast<bool>(output);
}

std::size_t parseOffset(const char* value) {
  return static_cast<std::size_t>(std::stoull(value, nullptr, 0));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: research_flatbuffer MODEL [VECTOR_OFFSET [LIMIT]]\n";
    return 2;
  }
  const Buffer buffer(argv[1]);
  if (buffer.size() < 8) return 3;
  if (argc >= 3 && std::string(argv[2]) == "ops") {
    printOps(buffer, argc >= 4 ? argv[3] : "");
    return 0;
  }
  if (argc >= 3 && std::string(argv[2]) == "oplist") {
    printOps(buffer, argc >= 4 ? argv[3] : "", false);
    return 0;
  }
  if (argc >= 4 && std::string(argv[2]) == "generate") {
    return generateNnColorData(buffer, argv[3]) ? 0 : 4;
  }
  if (argc >= 4 && std::string(argv[2]) == "generate-pis-flow-ai") {
    return generatePisFlowAiData(buffer, argv[3]) ? 0 : 4;
  }
  if (argc >= 4 && std::string(argv[2]) == "table") {
    printTable(buffer, parseOffset(argv[3]), "");
    return 0;
  }
  if (argc >= 3) {
    printTableVector(buffer, parseOffset(argv[2]),
                     argc >= 4 ? parseOffset(argv[3]) : 8);
    return 0;
  }
  const auto root = buffer.indirect(0);
  std::cout << "file bytes=" << buffer.size() << " root=" << hex(root) << '\n';
  printTable(buffer, root, "");
  return 0;
}

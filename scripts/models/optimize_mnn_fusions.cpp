// Embed constant convolution weights and fuse single-consumer Conv -> ReLU.
// Build with MNN schema/current and 3rd_party/flatbuffers/include headers.
// Weights remain unchanged; conversion runs beside the resident model assets.
#include <MNN_generated.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace MNN;

static int embedConstantWeights(NetT& net) {
    std::map<int, const BlobT*> constants;
    for (const auto& op : net.oplists) {
        if (op->type == OpType_Const && op->outputIndexes.size() == 1 && op->main.AsBlob())
            constants.emplace(op->outputIndexes[0], op->main.AsBlob());
    }
    int embedded = 0;
    for (const auto& op : net.oplists) {
        if ((op->type != OpType_Convolution && op->type != OpType_ConvolutionDepthwise) ||
            op->inputIndexes.size() != 3 || !op->main.AsConvolution2D() ||
            !op->main.AsConvolution2D()->common) continue;
        const auto weightIt = constants.find(op->inputIndexes[1]);
        const auto biasIt = constants.find(op->inputIndexes[2]);
        if (weightIt == constants.end() || biasIt == constants.end()) continue;
        const auto& weight = *weightIt->second;
        const auto& bias = *biasIt->second;
        auto& conv = *op->main.AsConvolution2D();
        const auto& common = *conv.common;
        if (weight.dataType != DataType_DT_FLOAT || bias.dataType != DataType_DT_FLOAT ||
            weight.dataFormat != MNN_DATA_FORMAT_NCHW || bias.dataFormat != MNN_DATA_FORMAT_NCHW ||
            !weight.external.empty() || !bias.external.empty() || common.group <= 0 ||
            common.inputCount <= 0 || common.outputCount <= 0 || common.kernelX <= 0 || common.kernelY <= 0 ||
            common.inputCount % common.group != 0 || !conv.weight.empty() || !conv.bias.empty()) continue;
        const std::vector<int32_t> expected = {common.outputCount, common.inputCount / common.group,
                                              common.kernelY, common.kernelX};
        const size_t expectedSize = size_t(expected[0]) * expected[1] * expected[2] * expected[3];
        if (weight.dims != expected || weight.float32s.size() != expectedSize ||
            bias.dims != std::vector<int32_t>{common.outputCount} ||
            bias.float32s.size() != size_t(common.outputCount)) continue;
        // Embedded weights use exactly the same OIHW order as the source Const.
        // This unlocks MNN's static convolution kernel selection and one-time packing.
        conv.weight = weight.float32s;
        conv.bias = bias.float32s;
        op->inputIndexes.resize(1);
        ++embedded;
    }
    std::set<int> live;
    const std::set<std::string> outputs(net.outputName.begin(), net.outputName.end());
    for (const auto& op : net.oplists) for (int index : op->inputIndexes) live.insert(index);
    net.oplists.erase(std::remove_if(net.oplists.begin(), net.oplists.end(), [&](const auto& op) {
        if (op->type != OpType_Const || op->outputIndexes.size() != 1) return false;
        const int index = op->outputIndexes[0];
        return index >= 0 && size_t(index) < net.tensorName.size() && !live.count(index) &&
               !outputs.count(net.tensorName[index]);
    }), net.oplists.end());
    return embedded;
}

static int fuseRelu(NetT& net) {
    std::map<int, std::vector<OpT*>> consumers;
    for (const auto& op : net.oplists)
        for (int index : op->inputIndexes) consumers[index].push_back(op.get());
    const std::set<std::string> outputs(net.outputName.begin(), net.outputName.end());
    std::set<OpT*> removed;
    for (const auto& op : net.oplists) {
        if ((op->type != OpType_Convolution && op->type != OpType_ConvolutionDepthwise) ||
            op->outputIndexes.size() != 1 || !op->main.AsConvolution2D() ||
            !op->main.AsConvolution2D()->common) continue;
        const int index = op->outputIndexes[0];
        if (index < 0 || size_t(index) >= net.tensorName.size())
            throw std::runtime_error("Convolution tensor index is outside the graph");
        if (outputs.count(net.tensorName[index]) || consumers[index].size() != 1) continue;
        auto* relu = consumers[index][0];
        if (relu->type != OpType_ReLU || relu->inputIndexes.size() != 1 ||
            relu->outputIndexes.size() != 1 || !relu->main.AsRelu() ||
            relu->main.AsRelu()->slope != 0.f) continue;
        op->main.AsConvolution2D()->common->relu = true;
        op->outputIndexes = relu->outputIndexes;
        removed.insert(relu);
    }
    net.oplists.erase(std::remove_if(net.oplists.begin(), net.oplists.end(),
        [&](const auto& op) { return removed.count(op.get()) != 0; }), net.oplists.end());
    return int(removed.size());
}

static std::unique_ptr<NetT> synthetic(bool branched, bool exported, float slope) {
    auto net = std::make_unique<NetT>();
    net->tensorName = {"input", "conv", "output", "branch"};
    net->outputName = exported ? std::vector<std::string>{"conv", "output"}
                               : std::vector<std::string>{"output"};
    auto conv = std::make_unique<OpT>();
    conv->type = OpType_Convolution; conv->inputIndexes = {0}; conv->outputIndexes = {1};
    conv->main.type = OpParameter_Convolution2D; conv->main.value = new Convolution2DT;
    conv->main.AsConvolution2D()->common = std::make_unique<Convolution2DCommonT>();
    conv->main.AsConvolution2D()->weight = {1.25f, -2.5f};
    conv->main.AsConvolution2D()->bias = {0.75f};
    net->oplists.emplace_back(std::move(conv));
    auto relu = std::make_unique<OpT>();
    relu->type = OpType_ReLU; relu->inputIndexes = {1}; relu->outputIndexes = {2};
    relu->main.type = OpParameter_Relu; relu->main.value = new ReluT;
    relu->main.AsRelu()->slope = slope;
    net->oplists.emplace_back(std::move(relu));
    if (branched) {
        auto branch = std::make_unique<OpT>();
        branch->type = OpType_ReLU; branch->inputIndexes = {1}; branch->outputIndexes = {3};
        net->oplists.emplace_back(std::move(branch));
    }
    return net;
}

static void selfTest() {
    auto ordinary = synthetic(false, false, 0.f);
    const auto weights = ordinary->oplists[0]->main.AsConvolution2D()->weight;
    const auto bias = ordinary->oplists[0]->main.AsConvolution2D()->bias;
    if (fuseRelu(*ordinary) != 1 || ordinary->oplists.size() != 1 ||
        ordinary->oplists[0]->outputIndexes != std::vector<int>{2} ||
        !ordinary->oplists[0]->main.AsConvolution2D()->common->relu ||
        ordinary->oplists[0]->main.AsConvolution2D()->weight != weights ||
        ordinary->oplists[0]->main.AsConvolution2D()->bias != bias)
        throw std::runtime_error("Single-consumer fusion or weight preservation failed");
    for (const auto& scenario : {std::tuple{true,false,0.f}, std::tuple{false,true,0.f},
                                 std::tuple{false,false,0.1f}}) {
        auto graph = synthetic(std::get<0>(scenario), std::get<1>(scenario), std::get<2>(scenario));
        if (fuseRelu(*graph) != 0) throw std::runtime_error("Unsafe ReLU fusion accepted");
    }
    for (bool wrongLayout : {false, true}) {
        auto graph = synthetic(false, false, 0.f);
        auto& op = *graph->oplists[0];
        auto& conv = *op.main.AsConvolution2D();
        conv.common->inputCount = 2; conv.common->outputCount = 1;
        op.inputIndexes = {0,4,5};
        graph->tensorName.insert(graph->tensorName.end(), {"weights", "bias"});
        for (bool isWeight : {true, false}) {
            auto constant = std::make_unique<OpT>();
            constant->type = OpType_Const; constant->outputIndexes = {isWeight ? 4 : 5};
            constant->main.type = OpParameter_Blob; constant->main.value = new BlobT;
            auto& blob = *constant->main.AsBlob();
            blob.dims = isWeight ? std::vector<int32_t>{1,2,1,1} : std::vector<int32_t>{1};
            blob.float32s = isWeight ? conv.weight : conv.bias;
            if (wrongLayout && isWeight) blob.dataFormat = MNN_DATA_FORMAT_NHWC;
            graph->oplists.emplace_back(std::move(constant));
        }
        conv.weight.clear(); conv.bias.clear();
        const int count = embedConstantWeights(*graph);
        if (wrongLayout ? count != 0 : count != 1 || conv.weight != weights || conv.bias != bias ||
                                           op.inputIndexes != std::vector<int>{0} || graph->oplists.size() != 2)
            throw std::runtime_error("Constant weight embedding changed parameters or accepted an unsafe layout");
    }
    std::cout << "self_test=passed branches=preserved exported_tensors=preserved leaky_relu=preserved"
                 " constant_weights=preserved unsafe_layout=rejected\n";
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") { selfTest(); return 0; }
    if (argc != 3 && (argc != 4 || std::string(argv[3]) != "--relu-only"))
        throw std::runtime_error("optimize_mnn_fusions input.mnn output.mnn [--relu-only] | --self-test");
    if (std::filesystem::exists(argv[2])) throw std::runtime_error("Output already exists");
    std::ifstream file(argv[1], std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read input model");
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    flatbuffers::Verifier verifier(bytes.data(), bytes.size());
    if (!VerifyNetBuffer(verifier)) throw std::runtime_error("Invalid MNN model");
    std::unique_ptr<NetT> net(GetNet(bytes.data())->UnPack());
    if (!net->subgraphs.empty()) throw std::runtime_error("Control-flow subgraphs are not supported by this helper");
    int conv = 0, dynamic = 0, relu = 0;
    for (const auto& op : net->oplists) {
        if (op->type == OpType_Convolution || op->type == OpType_ConvolutionDepthwise) {
            ++conv; if (op->inputIndexes.size() > 1) ++dynamic;
        }
        if (op->type == OpType_ReLU) ++relu;
    }
    const int embedded = argc == 3 ? embedConstantWeights(*net) : 0;
    const int fused = fuseRelu(*net);
    flatbuffers::FlatBufferBuilder builder;
    FinishNetBuffer(builder, Net::Pack(builder, net.get()));
    std::ofstream output(argv[2], std::ios::binary);
    output.write(reinterpret_cast<const char*>(builder.GetBufferPointer()), builder.GetSize());
    if (!output) throw std::runtime_error("Cannot write optimized model");
    std::cout << "convolutions=" << conv << " dynamic_weight_convolutions=" << dynamic
              << " embedded_constant_convolutions=" << embedded
              << " relu_before=" << relu << " fused_relu=" << fused << '\n';
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

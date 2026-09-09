// Compare two native MNN graphs with generated images, without reference fixtures.
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

struct Model {
    std::unique_ptr<MNN::Interpreter> interpreter;
    MNN::Session* session;
    explicit Model(const char* path) : interpreter(MNN::Interpreter::createFromFile(path)) {
        if (!interpreter) throw std::runtime_error("Cannot load model");
        MNN::ScheduleConfig config; config.numThread = 4;
        MNN::BackendConfig backend; backend.precision = MNN::BackendConfig::Precision_Low;
        backend.power = MNN::BackendConfig::Power_High; config.backendConfig = &backend;
        session = interpreter->createSession(config);
        if (!session) throw std::runtime_error("Cannot create session");
    }
    std::map<std::string, std::vector<float>> run(unsigned seed) {
        const auto& inputs = interpreter->getSessionInputAll(session);
        const auto& outputs = interpreter->getSessionOutputAll(session);
        if (inputs.size() != 2 || outputs.size() != 2) throw std::runtime_error("Model IO count differs");
        unsigned eye = 0;
        for (const auto& input : inputs) {
            if (input.second->shape() != std::vector<int>{1,3,96,960})
                throw std::runtime_error("Input shape differs");
            MNN::Tensor host(input.second, MNN::Tensor::CAFFE);
            for (int i=0;i<host.elementSize();++i)
                host.host<float>()[i] = seed == 0 ? 0.f : float((i*(17+seed*2)+eye*31+seed*97)%256);
            ++eye;
            if (!input.second->copyFromHostTensor(&host)) throw std::runtime_error("Input copy failed");
        }
        if (interpreter->runSession(session) != MNN::NO_ERROR) throw std::runtime_error("Inference failed");
        std::map<std::string, std::vector<float>> values;
        for (const auto& output : outputs) {
            if (output.second->shape() != std::vector<int>{1,2,48,480})
                throw std::runtime_error("Output shape differs");
            MNN::Tensor host(output.second, MNN::Tensor::CAFFE);
            if (!output.second->copyToHostTensor(&host)) throw std::runtime_error("Output copy failed");
            values[output.first] = {host.host<float>(), host.host<float>() + host.elementSize()};
        }
        return values;
    }
};
int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("compare_mnn_models original.mnn optimized.mnn");
    Model original(argv[1]), optimized(argv[2]);
    for (unsigned seed=0;seed<3;++seed) {
        auto a = original.run(seed), b = optimized.run(seed);
        for (const auto& output : a) {
            const auto& x = output.second;
            if (!b.count(output.first) || b.at(output.first).size() != x.size())
                throw std::runtime_error("Output identity differs");
            const auto& y = b.at(output.first);
            double sum = 0., maximum = 0., signal = 0.;
            for (size_t i=0;i<x.size();++i) {
                if (!std::isfinite(x[i]) || !std::isfinite(y[i])) throw std::runtime_error("Nonfinite output");
                const double difference = std::abs(double(x[i])-y[i]);
                sum += difference; maximum = std::max(maximum,difference); signal += std::abs(x[i]);
            }
            std::cout << "seed=" << seed << " output=" << output.first << " max_abs=" << maximum
                      << " mean_abs=" << sum/x.size() << " relative_l1=" << sum/std::max(signal,1.e-20) << '\n';
        }
    }
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

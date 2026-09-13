// 用系统的 Core ML 跑一个已解出的 .mlmodelc，输入输出都是 raw float32。
// 目的是给 MIL→ONNX 的导出一个**真实的参照**：Core ML 是这套权重的参考实现。
import CoreML
import Foundation

let arguments = CommandLine.arguments
guard arguments.count == 4 || arguments.count == 5 else {
    FileHandle.standardError.write("usage: coreml_run <model.mlmodelc> <in-dir> <out-dir> [cpu|all|gpu]\n".data(using: .utf8)!)
    exit(1)
}
let configuration = MLModelConfiguration()
// 默认 CPU：给参照要的是可复现，不是最快。
//
// 第四个参数存在是为了一件具体的事：**问出这套权重自己的 fp16 底线**。NNFlow 里有一步
// `flow = 加权平均的坐标 − 自己的坐标`（两个 ~13 量级的数相减得到 ~0.19），fp16 在那里
// 会灾难性地失去有效位。拿 float32 的参照去要求一个 fp16 的实现"相关 > 0.999"，比产品
// 自己都严——产品在 ANE 上跑的也是 fp16。`all` 让 Core ML 走 ANE/GPU，与 `cpu` 的差
// 就是这个模型在 fp16 下的条件数。
switch arguments.count == 5 ? arguments[4] : "cpu" {
case "all": configuration.computeUnits = .all
case "gpu": configuration.computeUnits = .cpuAndGPU
default: configuration.computeUnits = .cpuOnly
}
let model = try MLModel(contentsOf: URL(fileURLWithPath: arguments[1]), configuration: configuration)

var features: [String: MLFeatureValue] = [:]
for (name, description) in model.modelDescription.inputDescriptionsByName {
    guard let constraint = description.multiArrayConstraint else {
        FileHandle.standardError.write("input \(name) is not a multiarray\n".data(using: .utf8)!)
        exit(2)
    }
    let shape = constraint.shape.map { $0.intValue }
    let count = shape.reduce(1, *)
    let path = arguments[2] + "/" + name + ".f32"
    guard let data = FileManager.default.contents(atPath: path) else {
        FileHandle.standardError.write("missing \(path)\n".data(using: .utf8)!)
        exit(3)
    }
    guard data.count == count * 4 else {
        FileHandle.standardError.write("\(name): expected \(count * 4) bytes, got \(data.count)\n".data(using: .utf8)!)
        exit(4)
    }
    let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
    data.withUnsafeBytes { raw in
        let source = raw.bindMemory(to: Float32.self)
        let destination = array.dataPointer.bindMemory(to: Float32.self, capacity: count)
        for index in 0..<count { destination[index] = source[index] }
    }
    features[name] = MLFeatureValue(multiArray: array)
    print("fed \(name) shape=\(shape)")
}
let prediction = try model.prediction(from: try MLDictionaryFeatureProvider(dictionary: features))
for name in prediction.featureNames {
    guard let array = prediction.featureValue(for: name)?.multiArrayValue else { continue }
    let count = array.count
    var bytes = Data(count: count * 4)
    array.dataPointer.withMemoryRebound(to: Float32.self, capacity: count) { source in
        bytes.withUnsafeMutableBytes { raw in
            let destination = raw.bindMemory(to: Float32.self)
            for index in 0..<count { destination[index] = source[index] }
        }
    }
    let path = arguments[3] + "/" + name + ".f32"
    try bytes.write(to: URL(fileURLWithPath: path))
    print("wrote \(name) shape=\(array.shape.map { $0.intValue }) floats=\(count)")
}

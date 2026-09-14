// swiftc -O tools/dev/coreml_benchmark.swift -o /tmp/coreml-benchmark
// Inputs: one dense float32 <feature-name>.f32 file per model input.
// Outputs use logical MLMultiArray indexing; physical storage may be padded/fp16.
import CoreML
import Foundation

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}
func run() throws {
let args = CommandLine.arguments
guard args.count == 7, let iterations = Int(args[5]), iterations > 0,
      let warmup = Int(args[6]), warmup >= 0 else {
    fail("usage: coreml-benchmark <model.mlmodelc> <input-dir> <output-dir> <all|gpu|ane|cpu|all-fast|gpu-fast> <iterations> <warmup>")
}
let policy = args[4]
let configuration = MLModelConfiguration()
switch policy {
case "all", "all-fast": configuration.computeUnits = .all
case "gpu", "gpu-fast": configuration.computeUnits = .cpuAndGPU
case "ane": configuration.computeUnits = .cpuAndNeuralEngine
case "cpu": configuration.computeUnits = .cpuOnly
default: fail("unknown policy: " + policy)
}
if policy.hasSuffix("-fast") {
    if #available(macOS 15.0, *) {
        configuration.optimizationHints.specializationStrategy = .fastPrediction
    } else { fail("fast specialization requires macOS 15") }
}
let outputRoot = URL(fileURLWithPath: args[3], isDirectory: true)
// Never overwrite a previous measurement's tensors.
if FileManager.default.fileExists(atPath: outputRoot.path) { fail("output directory already exists") }
let loadStart = ProcessInfo.processInfo.systemUptime
let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: configuration)
let loadMs = (ProcessInfo.processInfo.systemUptime - loadStart) * 1000
var features: [String: MLFeatureValue] = [:]
for (name, description) in model.modelDescription.inputDescriptionsByName {
    guard let constraint = description.multiArrayConstraint else { fail("not a tensor: " + name) }
    let array = try MLMultiArray(shape: constraint.shape, dataType: .float32)
    let input = URL(fileURLWithPath: args[2]).appendingPathComponent(name + ".f32")
    let data = try Data(contentsOf: input)
    guard data.count == array.count * MemoryLayout<Float>.size else { fail("wrong input size: " + name) }
    // MLMultiArray's allocated float32 input is dense; reject an unexpected layout.
    var stride = 1
    for axis in array.shape.indices.reversed() {
        guard array.strides[axis].intValue == stride else { fail("non-dense input allocation") }
        stride *= array.shape[axis].intValue
    }
    data.withUnsafeBytes { array.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: data.count) }
    features[name] = MLFeatureValue(multiArray: array)
}
let input = try MLDictionaryFeatureProvider(dictionary: features)
var times: [Double] = []
try FileManager.default.createDirectory(at: outputRoot, withIntermediateDirectories: true)
for index in 0..<(warmup + iterations) {
    try autoreleasepool {
        let start = ProcessInfo.processInfo.systemUptime
        let output = try model.prediction(from: input)
        let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
        if index >= warmup { times.append(ms) }
        if index == warmup + iterations - 1 {
            for name in output.featureNames.sorted() {
                guard let array = output.featureValue(for: name)?.multiArrayValue else {
                    fail("not a tensor output: " + name)
                }
                let values = (0..<array.count).map { array[$0].floatValue }
                guard values.allSatisfy({ $0.isFinite }) else { fail("non-finite output: " + name) }
                let data = values.withUnsafeBytes { Data($0) }
                try data.write(to: outputRoot.appendingPathComponent(name + ".f32"), options: .withoutOverwriting)
            }
        }
    }
}
let sorted = times.sorted()
let result: [String: Any] = [
    "policy": policy, "iterations": iterations, "warmup": warmup,
    "load_ms": loadMs, "prediction_mean_ms": times.reduce(0, +) / Double(times.count),
    "prediction_median_ms": sorted[sorted.count / 2],
    "prediction_p95_ms": sorted[max(0, Int(ceil(Double(sorted.count) * 0.95)) - 1)],
    "prediction_ms": times,
]
let json = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
try json.write(to: outputRoot.appendingPathComponent("timing.json"), options: .withoutOverwriting)
FileHandle.standardOutput.write(json)
FileHandle.standardOutput.write(Data("\n".utf8))
}
do { try run() } catch { fail(error.localizedDescription) }

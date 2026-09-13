#include "pano/recipes/highprecision/temporal.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <optional>
using namespace pano;
using namespace pano::recipes::highprecision;
namespace {
Features features(unsigned frame) {
    Features result;
    const std::size_t sizes[] = {2*192*6*48,2*192*6*48,2*192*12*96,2*192*12*96};
    for (unsigned f=0; f<4; ++f) {
        result[f].resize(sizes[f]);
        for (std::size_t i=0; i<sizes[f]; ++i) result[f][i] = float(frame*13+f) + float(i%127)/128;
    }
    return result;
}
Flows flows(unsigned frame) {
    Flows result;
    for (unsigned i=0; i<2; ++i) result[i].assign(2*96*768, float(frame*2+i));
    return result;
}
bool equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}
bool equal(const FlowInputViews& a, const FlowInputs& b) {
    for (unsigned f=0; f<4; ++f)
        for (unsigned t=0; t<3; ++t) if (!equal(a.features[f][t], b.features[f][t])) return false;
    for (unsigned i=0; i<2; ++i)
        if (!equal(a.previousFlow[i], b.previousFlow[i]) || !equal(a.iterationContext[i], b.iterationContext[i])) return false;
    return a.isFirstFrame == b.isFirstFrame;
}
}
int main() {
    FlowHistory ring;
    if (ring.commit(flows(0))) return 1;
    std::optional<FlowInputs> previous;
    std::optional<Flows> previousFlow;
    const float* priorFeature = nullptr;
    const float* priorFlow = nullptr;
    const float* context = nullptr;
    for (unsigned frame=0; frame<10; ++frame) {
        auto current = features(frame);
        auto oracle = prepareFlowInputs(current, previous ? &*previous : nullptr, previousFlow ? &*previousFlow : nullptr);
        auto raw = current[0].data();
        auto view = ring.prepare(std::move(current));
        if (!oracle || !view || !equal(view.value(), oracle.value()) || !ring.pending() || ring.frameCount()!=frame) return 1;
        if (view.value().features[0][2].data()!=raw) return 1; // ownership moved, no copy
        if (frame && (view.value().features[0][1].data()!=priorFeature || view.value().previousFlow[0].data()!=priorFlow || view.value().iterationContext[0].data()!=context)) return 1;
        if (!frame && view.value().features[0][0].data()!=raw) return 1;
        context = view.value().iterationContext[0].data();
        if (ring.prepare(features(100))) return 1; // no overwrite of pending data
        if (!equal(view.value(), oracle.value())) return 1;
        if (frame%2==0) {
            ring.discard(); // failed model/blend does not advance the pair
            if (ring.pending() || ring.frameCount()!=frame) return 1;
            view = ring.prepare(features(frame));
            if (!view || !equal(view.value(), oracle.value())) return 1;
        }
        auto invalid = Flows{};
        if (ring.commit(std::move(invalid)) || !ring.pending()) return 1;
        priorFeature = view.value().features[0][2].data();
        auto nextFlow = flows(frame);
        priorFlow = nextFlow[0].data();
        previousFlow = nextFlow;
        if (!ring.commit(std::move(nextFlow)) || ring.pending() || ring.frameCount()!=frame+1) return 1;
        previous = std::move(oracle).value();
    }
    ring.reset();
    if (ring.frameCount() || ring.pending()) return 1;
    auto invalid = features(0); invalid[2].pop_back();
    if (ring.prepare(std::move(invalid)) || ring.pending()) return 1;
    auto first = features(44);
    auto oracle = prepareFlowInputs(first);
    auto view = ring.prepare(std::move(first));
    if (!view || !oracle || !equal(view.value(), oracle.value())) return 1;
    ring.reset(); // reset with pending frame
    if (ring.pending() || ring.frameCount()) return 1;
    std::puts("Temporal ring matches owning oracle; rollback, reset and borrowed storage verified");
}

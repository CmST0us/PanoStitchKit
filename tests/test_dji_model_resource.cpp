#include "panostitchkit/dji_model_resource.hpp"
#include "fixtures/pis_flow_ai_coreml_golden.hpp"
#include <algorithm>
#include <array>
#include <iostream>
int main() {
    std::array<std::uint8_t,65> encoded{};
    for(std::size_t i=0;i<encoded.size();++i) encoded[i]=static_cast<std::uint8_t>(i*19+7);
    const auto original=encoded;
    for(std::size_t size=1;size<=encoded.size();++size) {
        auto result=panostitchkit::decodeDjiDInferModelResource(encoded.data(),size);
        if(!result || result.value().size()!=size || !std::equal(result.value().begin(),result.value().end(),ordinary_coreml_fixture::decoded_bytes) || encoded!=original) {
            std::cerr<<"dInfer decode differs from native bytes at length "<<size<<'\n';return 1;
        }
    }
    if(panostitchkit::decodeDjiDInferModelResource(nullptr,65) ||
       panostitchkit::decodeDjiDInferModelResource(encoded.data(),0))return 1;
    std::cout<<"dInfer resource decode: native bytes, SIMD tails, invalid inputs passed\n";
}

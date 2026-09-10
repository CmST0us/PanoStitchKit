#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "fixtures/pis_flow_ai_coreml_fixture.hpp"
#include "fixtures/pis_flow_ai_coreml_golden.hpp"
#include "fixtures/pis_flow_ai_pack_fixture.hpp"
#include <mach-o/dyld.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <unistd.h>

namespace {
void require(bool value,const char*message){if(!value)throw std::runtime_error(message);}
void noPrivateLibraries() {
    for(std::uint32_t i=0;i<_dyld_image_count();++i) {
        const std::string name=_dyld_get_image_name(i);
        for(const char*forbidden:{"DJI Studio.app","DualStitcher.framework","libdInfer","libMNN","ml_fis.framework","openmcv2.framework","PanoPreview"})
            require(name.find(forbidden)==std::string::npos,"Model test loaded a private library");
    }
}
}
int main()try {
    using namespace panostitchkit;
    noPrivateLibraries();
    const std::filesystem::path root=std::filesystem::path(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)/
        "Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc";
    DjiPisFlowAiCoreMlModel model;
    require(!model.ready(),"New model ready");
    auto first=ordinary_coreml_fixture::input(0,0),second=ordinary_coreml_fixture::input(1,0);
    require(!model.predict(first,second),"Uninitialized predict succeeded");
    auto status=model.initialize(root.string(),DjiCoreMlComputeUnits::all);
    if(!status)throw std::runtime_error(status.message);
    for(unsigned trial=0;trial<3;++trial) {
        first=ordinary_coreml_fixture::input(0,trial);second=ordinary_coreml_fixture::input(1,trial);
        auto result=model.predict(first,second);if(!result)throw std::runtime_error(result.status().message);
        for(unsigned eye=0;eye<2;++eye)require(ordinary_coreml_fixture::hash(result.value().half_bits[eye])==ordinary_coreml_fixture::output_hashes[trial][eye],"Native model output bits changed");
        require(first==ordinary_coreml_fixture::input(0,trial)&&second==ordinary_coreml_fixture::input(1,trial),"Model altered input pixels");
    }
    for(unsigned format=0;format<2;++format){
        auto pf=format?PixelFormat::bgra8:PixelFormat::rgba8;
        auto a=ai_pack_fixture::input(0,pf),b=ai_pack_fixture::input(1,pf);
        auto result=model.predictImages(a.view(),b.view());if(!result)throw std::runtime_error(result.status().message);
        for(unsigned eye=0;eye<2;++eye)require(ordinary_coreml_fixture::hash(result.value().half_bits[eye])==ordinary_coreml_fixture::output_hashes[format+3][eye],"Native image-to-model output bits changed");
        require(a.pixels==ai_pack_fixture::input(0,pf).pixels && b.pixels==ai_pack_fixture::input(1,pf).pixels,"Image prediction modified inputs");
        b.format=format?PixelFormat::rgba8:PixelFormat::bgra8;
        require(!model.predictImages(a.view(),b.view()),"Mixed model image formats accepted");
    }
    auto invalid=first;invalid[0]=std::numeric_limits<float>::infinity();require(!model.predict(invalid,second),"Infinite input accepted");
    invalid[0]=-1;require(!model.predict(invalid,second),"Negative pixel accepted");
    invalid[0]=256;require(!model.predict(invalid,second),"Pixel above 255 accepted");
    invalid.pop_back();require(!model.predict(invalid,second),"Wrong tensor size accepted");
    require(!model.initialize(root.string(),static_cast<DjiCoreMlComputeUnits>(-1))&&!model.ready(),"Invalid reinit retained old model");
    status=model.initialize(root.string(),DjiCoreMlComputeUnits::all);if(!status)throw std::runtime_error(status.message);
    auto again=model.predict(ordinary_coreml_fixture::input(0,0),ordinary_coreml_fixture::input(1,0));
    require(again.ok()&&ordinary_coreml_fixture::hash(again.value().half_bits[0])==ordinary_coreml_fixture::output_hashes[0][0],"Fresh model differs from first frame");
    model.reset();require(!model.ready()&&!model.predict(first,second),"Reset model still predicts");
    require(!model.initialize((root/"missing").string(),DjiCoreMlComputeUnits::all),"Missing resources accepted");
    // Data corruption must be rejected before system Core ML is asked to load it.
    namespace fs=std::filesystem;
    std::string pattern=(fs::temp_directory_path()/"pano-model-corrupt-XXXXXX").string();
    std::vector<char> writable(pattern.begin(),pattern.end());writable.push_back(0);
    require(mkdtemp(writable.data()),"Cannot create corruption fixture");
    struct Cleanup {fs::path path;~Cleanup(){std::error_code e;fs::remove_all(path,e);}} cleanup{writable.data()};
    for(const auto&entry:fs::recursive_directory_iterator(root))if(entry.is_regular_file()) {
        const auto destination=cleanup.path/entry.path().lexically_relative(root);
        fs::create_directories(destination.parent_path());fs::copy_file(entry.path(),destination);
    }
    std::fstream altered(cleanup.path/"metadata.json.eng.enc",std::ios::in|std::ios::out|std::ios::binary);altered.put('\0');altered.close();
    auto corrupt=model.initialize(cleanup.path.string(),DjiCoreMlComputeUnits::all);
    require(!corrupt&&corrupt.message.find("fingerprint")!=std::string::npos,"Corrupt model resource not rejected by fingerprint");
    noPrivateLibraries();
    std::cout<<"Core ML ordinary model: 5 native output goldens (including RGBA/BGRA images), reinit, invalid data; no private libraries\n";
    return 0;
}catch(const std::exception&error){std::cerr<<error.what()<<'\n';return 1;}

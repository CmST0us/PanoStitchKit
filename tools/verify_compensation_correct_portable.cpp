#include "../src/internal/compensation_correct_portable.hpp"
#include "../tests/ai_compensation_corrected_fixture.hpp"
#include "../tests/ai_compensation_corrected_golden.hpp"
#include "panostitchkit/edge_compensation.hpp"
#include <iostream>
#include <stdexcept>
int main()try{
 using namespace panostitchkit;unsigned passed=0,failed=0;
 for(unsigned seq=0;seq<12;++seq){auto& dims=ai_compensation_analyzer_fixture::shapes[seq%6];DjiAiCompensationAnalyzer analyzer;
  if(!analyzer.initialize(dims[0],dims[1],seq%2))throw std::runtime_error("Initialize failed");
  for(unsigned frame=0;frame<4;++frame){auto a=ai_compensation_analyzer_fixture::image(seq,frame,0),b=ai_compensation_analyzer_fixture::image(seq,frame,1);
   auto p=analyzer.processForRender(a.view(),b.view(),frame%2);if(!p)throw std::runtime_error(p.status().message);
   if(ai_compensation_corrected_fixture::parameterHash(p.value().parameters)!=ai_compensation_corrected_fixture::hashes[seq][frame][1])throw std::runtime_error("Parameter reference mismatch");
   auto oldA=a.pixels,oldB=b.pixels;auto r=internal::correctCompensationPortable(a.view(),b.view(),p.value().parameters,seq%2+1);
   if(!r)throw std::runtime_error(r.status().message);
   if(oldA!=a.pixels||oldB!=b.pixels)throw std::runtime_error("Input changed");
   bool equal=ai_compensation_corrected_fixture::imageHash(r.value())==ai_compensation_corrected_fixture::hashes[seq][frame][2];
   passed+=equal;failed+=!equal;std::cout<<"sequence="<<seq<<" frame="<<frame<<" passed="<<equal<<std::endl;
  }
 }
 std::cout<<"passed="<<passed<<" failed="<<failed<<std::endl;return failed?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}

// Replaces expanded bilinear subgraphs with MNN's native half-pixel Interp.
// The manifest comes from the model parser, and weights stay on this machine.
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/NeuralNetWorkOp.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace MNN::Express;
int main(int argc,char** argv)try{
    if(argc!=4)throw std::runtime_error("optimize_mnn_interpolation input.mnn manifest.tsv output.mnn");
    if(std::filesystem::exists(argv[3]))throw std::runtime_error("Output already exists");
    auto graph=Variable::loadMap(argv[1]);
    std::ifstream manifest(argv[2]);if(!manifest)throw std::runtime_error("Cannot read manifest");
    std::string name,input;int w,h,align,count=0;
    while(manifest>>name>>input>>w>>h>>align){
        auto from=graph.find(input),to=graph.find(name);
        if(from==graph.end() || to==graph.end() || w<2 || h<2 || w>16384 || h>16384 || (align!=0 && align!=1))
            throw std::runtime_error("Invalid interpolation replacement: "+name);
        const auto* info=to->second->getInfo();
        if(!info || info->dim.size()!=4 || info->order!=NCHW || info->dim[2]!=h || info->dim[3]!=w)
            throw std::runtime_error("Interpolation target geometry differs: "+name);
        auto value=_Convert(_Interp({_Convert(from->second,NC4HW4)},2.f,2.f,w,h,2,align!=0),NCHW);
        value->setName(name);Variable::replace(to->second,value);++count;
    }
    if(!manifest.eof() || !count || !graph.count("out0") || !graph.count("out1"))
        throw std::runtime_error("Incomplete interpolation manifest or graph");
    Variable::save({graph.at("out0"),graph.at("out1")},argv[3]);
    std::cout<<"native_bilinear_nodes="<<count<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

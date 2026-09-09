// Diagnostic arithmetic candidates only; not selected as the SDK algorithm.
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
#include "../tests/ai_edge_golden.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <array>
#include <functional>
namespace {
using Tree=std::vector<int>;
std::vector<Tree> trees(unsigned begin,unsigned count){
    if(count==1)return {{int(begin)}};
    std::vector<Tree> result;
    for(unsigned split=1;split<count;++split)for(const auto& left:trees(begin,split))for(const auto& right:trees(begin+split,count-split)){
        Tree out=left;out.insert(out.end(),right.begin(),right.end());out.push_back(-1);result.push_back(std::move(out));}
    return result;
}
float reduceTree(const Tree& tree,const std::array<float,5>& values,bool fused_weight){
    struct Term {float value;bool raw;};std::array<Term,5> stack{};unsigned size=0;
    for(int token:tree){
        if(token>=0){stack[size++]={values[token],fused_weight};continue;}
        const auto b=stack[--size],a=stack[--size];float value;
        if(a.raw && b.raw){volatile float product=a.value*0.04f;value=std::fma(b.value,0.04f,product);}
        else if(a.raw)value=std::fma(a.value,0.04f,b.value);
        else if(b.raw)value=std::fma(b.value,0.04f,a.value);
        else value=a.value+b.value;
        stack[size++]={value,false};
    }
    return stack[0].value;
}
}
int main(int argc,char** argv)try{
    using namespace panostitchkit;bool exact=false;
    std::filesystem::path reference;
    bool dump=false,search=false,tree_search=false;
    if(argc==3){const std::string option=argv[1];dump=option=="--native-output";
        tree_search=option=="--search-tree";search=option=="--search-order" || tree_search;
        if(!dump && !search && option!="--reference")throw std::runtime_error("Unknown option");reference=argv[2];}
    else if(argc!=1)throw std::runtime_error("Usage: pano_ai_box_probe [--native-output new_directory | --reference directory | --search-order directory | --search-tree directory]");
    if(dump && !std::filesystem::create_directory(reference))throw std::runtime_error("Output directory exists");
    std::vector<std::vector<float>> references;
    if(!reference.empty())for(unsigned shape=0;shape<3;++shape)for(unsigned frame=0;frame<4;++frame){
        const auto w=ai_temporal_fixture::widths[shape],h=ai_temporal_fixture::heights[shape];
        const auto path=reference/(std::to_string(shape)+"-"+std::to_string(frame)+".f32le");
        std::vector<float> values;
        if(dump){auto result=finishDjiAiFusedFlow(ai_temporal_fixture::bidirectional(w,h,frame,0));
            if(!result)throw std::runtime_error(result.status().message);values=std::move(result.value().values);
        }else{
            std::ifstream input(path,std::ios::binary|std::ios::ate);
            if(!input || input.tellg()!=std::streamoff(w*h*2*sizeof(float)))throw std::runtime_error("Reference size differs");
            input.seekg(0);values.resize(w*h*2);
            for(auto& value:values){std::uint32_t bits=0;for(unsigned i=0;i<4;++i){const int b=input.get();if(b<0)throw std::runtime_error("Truncated reference");bits|=std::uint32_t(b)<<(8*i);}std::memcpy(&value,&bits,4);}
        }
        if(ai_temporal_fixture::hash(values)!=ai_temporal_fixture::finish_hashes[shape][frame])throw std::runtime_error("Reference is not native golden");
        if(dump){std::ofstream output(path,std::ios::binary);
            for(float value:values){std::uint32_t bits;std::memcpy(&bits,&value,4);for(unsigned i=0;i<4;++i)output.put(char(bits>>(8*i)));}
            output.close();if(!output)throw std::runtime_error("Reference write failed");}
        references.push_back(std::move(values));
    }
    if(dump){std::cout<<"native_reference_hashes=12 all_match=1\n";return 0;}
    if(search){
        // Only interior values: wrap-edge processing changes the first/last ten
        // columns. Collect windows from four independently validated frames.
        struct Sample {std::array<float,25> window;float expected;};
        std::vector<Sample> samples;
        constexpr unsigned w=480,h=48;
        for(unsigned frame=0;frame<4;++frame){
            const auto input=ai_temporal_fixture::bidirectional(w,h,frame,0);
            for(unsigned i=0;i<64;++i){const auto index=(i*997) % ((w-20)*(h-4)*2);
                const auto c=index%2,x=10+(index/2)%(w-20),y=2+(index/2)/(w-20);Sample sample{};
                sample.expected=references[4+frame][(y*w+x)*2+c];
                for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx)sample.window[(dy+2)*5+dx+2]=input.values[(int(y)+dy)*input.row_stride+(int(x)+dx)*2+c];
                samples.push_back(sample);
            }
        }
        if(tree_search){
            const auto candidates=trees(0,5);
            if(candidates.size()!=14)throw std::runtime_error("Invalid binary tree enumeration");
            // Check enumeration against an exact integer sum independent of tree.
            for(const auto& tree:candidates)if(reduceTree(tree,{1,2,3,4,5},false)!=15)throw std::runtime_error("Invalid tree evaluation");
            unsigned checked=0,survivors=0,best=0;
            for(unsigned mode=0;mode<3;++mode)for(unsigned inner=0;inner<candidates.size();++inner)for(unsigned outer=0;outer<candidates.size();++outer){
                std::array<unsigned,5> rows={0,1,2,3,4};
                do {std::array<unsigned,5> cols={0,1,2,3,4};
                    do {++checked;unsigned prefix=0;
                        for(const auto& sample:samples){std::array<float,5> partial{};
                            for(unsigned y=0;y<5;++y){std::array<float,5> values{};
                                for(unsigned x=0;x<5;++x){const auto value=sample.window[rows[y]*5+cols[x]];
                                    if(mode==0){volatile float product=value*0.04f;values[x]=product;}else values[x]=value;}
                                partial[y]=reduceTree(candidates[inner],values,mode==1);
                            }
                            float value=reduceTree(candidates[outer],partial,false);if(mode==2)value*=0.04f;
                            if(std::memcmp(&value,&sample.expected,4))break;++prefix;
                        }
                        best=std::max(best,prefix);
                        if(prefix==samples.size()){++survivors;std::cout<<"mode="<<mode<<" inner_tree="<<inner<<" outer_tree="<<outer<<" rows=";for(auto v:rows)std::cout<<v;std::cout<<" cols=";for(auto v:cols)std::cout<<v;std::cout<<" sampled_match=1\n";}
                    }while(std::next_permutation(cols.begin(),cols.end()));
                }while(std::next_permutation(rows.begin(),rows.end()));
            }
            std::cout<<"tree_orders_checked="<<checked<<" survivors="<<survivors<<" best_prefix="<<best<<" samples="<<samples.size()<<'\n';
            return survivors?0:1;
        }
        unsigned survivors=0,best=0,checked=0;
        for(unsigned mode=0;mode<4;++mode){std::array<unsigned,5> rows={0,1,2,3,4};
            do {std::array<unsigned,5> cols={0,1,2,3,4};
                do {++checked;unsigned prefix=0;
                    for(const auto& sample:samples){float sum=0;
                        for(auto row:rows){float partial=0;
                            for(auto col:cols){const auto v=sample.window[row*5+col];
                                if(mode==0)sum=std::fma(v,0.04f,sum);
                                else if(mode==1){volatile float product=v*0.04f;sum+=product;}
                                else if(mode==2)partial=std::fma(v,0.04f,partial);
                                else sum+=v;
                            }
                            if(mode==2)sum+=partial;
                        }
                        if(mode==3)sum*=0.04f;
                        if(std::memcmp(&sum,&sample.expected,4))break;
                        ++prefix;
                    }
                    best=std::max(best,prefix);
                    if(prefix==samples.size()){++survivors;std::cout<<"mode="<<mode<<" rows=";for(auto v:rows)std::cout<<v;std::cout<<" columns=";for(auto v:cols)std::cout<<v;std::cout<<" sampled_match=1\n";}
                }while(std::next_permutation(cols.begin(),cols.end()));
            }while(std::next_permutation(rows.begin(),rows.end()));
        }
        std::cout<<"orders_checked="<<checked<<" survivors="<<survivors<<" best_prefix="<<best<<" samples="<<samples.size()<<'\n';
        return survivors?0:1;
    }
    for(unsigned policy=0;policy<80;++policy){unsigned matches=0;
        std::size_t differing=0;float maximum=0;
        for(unsigned shape=0;shape<3;++shape)for(unsigned frame=0;frame<4;++frame){
            const auto w=ai_temporal_fixture::widths[shape],h=ai_temporal_fixture::heights[shape];
            const auto input=ai_temporal_fixture::bidirectional(w,h,frame,0);
            auto edge=processDjiPisFlowAiWrapEdges(input.view());
            if(!edge || ai_temporal_fixture::hash(edge.value().values)!=ai_temporal_fixture::edge_hashes[shape][frame])throw std::runtime_error("Edge stage does not match native; box isolation invalid");
            FlowField filtered;filtered.width=w;filtered.height=h;filtered.row_stride=w*2;filtered.values.resize(w*h*2);
            const float weight=policy>=12 && policy<24?0.040008544921875f:0.04f;
            const auto mode=policy%6;const bool transpose=(policy/6)%2;
            for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)for(unsigned c=0;c<2;++c){
                if(policy>=64){
                    const unsigned k=(policy-64)%8;
                    const float coefficient=policy>=72?((k&2)?0x1.999998p-3f:0x1.99999ap-3f):((k&2)?0.199951171875f:0.2f);
                    const float outer=policy>=72?((k&2)?0x1.99999ap-3f:0x1.999998p-3f):coefficient;
                    float sum=0;
                    for(int a=-2;a<=2;++a){float row=0;
                        for(int b=-2;b<=2;++b){const int dx=k&4?a:b,dy=k&4?b:a;
                            const auto ix=std::clamp(int(x)+dx,0,int(w)-1),iy=std::clamp(int(y)+dy,0,int(h)-1);
                            const float value=input.values[iy*input.row_stride+ix*2+c];
                            if(k&1){volatile float product=value*coefficient;row+=product;}else row=std::fma(value,coefficient,row);
                        }
                        if(k&1){volatile float product=row*outer;sum+=product;}else sum=std::fma(row,outer,sum);
                    }
                    filtered.values[y*filtered.row_stride+x*2+c]=sum;continue;
                }
                if(policy>=24){
                    const unsigned k=policy-24,lane_counts[]={2,4,5,8,16};
                    const auto lanes=lane_counts[(k/4)%5];float partial[16]{};
                    for(unsigned i=0;i<25;++i){const int a=int(i/5)-2,b=int(i%5)-2;
                        const int dx=k>=20?a:b,dy=k>=20?b:a;
                        const auto ix=std::clamp(int(x)+dx,0,int(w)-1),iy=std::clamp(int(y)+dy,0,int(h)-1);
                        const float value=input.values[iy*input.row_stride+ix*2+c];
                        auto& acc=partial[i%lanes];
                        if(k%4<2)acc=std::fma(value,weight,acc);
                        else {volatile float product=value*weight;acc+=product;}
                    }
                    float value=0;
                    if(k%2==0)for(unsigned i=0;i<lanes;++i)value+=partial[i];
                    else {unsigned count=lanes;while(count>1){unsigned next=0;for(unsigned i=0;i<count;i+=2)partial[next++]=i+1<count?partial[i]+partial[i+1]:partial[i];count=next;}value=partial[0];}
                    filtered.values[y*filtered.row_stride+x*2+c]=value;continue;
                }
                float sum=0;
                for(int a=-2;a<=2;++a){float row=0;
                    for(int b=-2;b<=2;++b){
                        const int dx=transpose?a:b,dy=transpose?b:a;
                        const auto ix=std::clamp(int(x)+dx,0,int(w)-1),iy=std::clamp(int(y)+dy,0,int(h)-1);
                        const float value=input.values[iy*input.row_stride+ix*2+c];
                        if(mode==0)sum=std::fma(value,weight,sum);
                        else if(mode==1){volatile float product=value*weight;sum+=product;}
                        else if(mode==2)sum+=value;
                        else if(mode==3)row=std::fma(value,weight,row);
                        else row+=value;
                    }
                    if(mode==3)sum+=row;
                    else if(mode==4)sum=std::fma(row,weight,sum);
                    else if(mode==5){volatile float product=row*weight;sum+=product;}
                }
                filtered.values[y*filtered.row_stride+x*2+c]=mode==2?sum*weight:sum;
            }
            auto output=processDjiPisFlowAiWrapEdges(filtered.view());if(!output)throw std::runtime_error(output.status().message);
            matches+=ai_temporal_fixture::hash(output.value().values)==ai_temporal_fixture::finish_hashes[shape][frame];
            if(!references.empty())for(std::size_t i=0;i<output.value().values.size();++i){
                const auto a=output.value().values[i],b=references[shape*4+frame][i];
                differing+=std::memcmp(&a,&b,4)!=0;maximum=std::max(maximum,std::abs(a-b));}
        }
        std::cout<<"policy="<<policy<<" matching_hashes="<<matches<<" total=12";
        if(!references.empty())std::cout<<" mismatched_values="<<differing<<" max_abs="<<maximum;
        std::cout<<'\n';exact|=matches==12;
    }
    return exact?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

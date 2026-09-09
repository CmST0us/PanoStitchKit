// Local-only candidates against hash-gated instrumented Metal sample records.
// Modes 0..19: fraction precision and interpolation order; 20..27: final
// rounding; 28..31: separable rounding; 32..63: common-exponent input truncation;
// 64..95: common-exponent input rounding away; 96..127: accumulator rounding
// away with positive zero; 128..159: truncate individual weighted products
// before summation; 160..191: intermediate normalized precision (25..40
// bits, nearest-even/nearest-away) before final nearest-away conversion.
// Modes 192..255: product-derived shared exponent (maximum magnitude or
// maximum positive/negative subtotal), then truncated products.
// Mode 256: sum of operand exponents before mantissa-product normalization,
// 39-bit truncation and final nearest-away conversion.
// Mode 257: integer-only implementation of mode 256.
// Alignment precision sweeps use 23..54 significant bits.
// Optional CSV path and mode number dump unscaled residuals from raw traces.
// These are diagnostic hypotheses, not an SDK implementation.
#include "../tests/ai_warp_fixture.hpp"
#include "../src/internal/metal_float_sampler.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <stdexcept>
int main(int argc,char** argv)try{
 if(argc<2 || argc>4)return 2;
 std::ofstream residuals;if(argc>=3){residuals.open(argv[2]);if(!residuals)return 2;residuals<<std::setprecision(17);residuals<<"shape,trial,pixel,channel,a,b,d,e,fx,fy,candidate,expected\n";}
 std::size_t match[258]{},total=0;float largest[258]{};
 for(unsigned shape=0;shape<3;++shape)for(unsigned trial=1;trial<4;++trial){
  const auto w=ai_warp_fixture::widths[shape],h=ai_warp_fixture::heights[shape];
  std::vector<float> trace(w*h*4);std::ifstream file(std::filesystem::path(argv[1])/(std::to_string(shape)+"-"+std::to_string(trial)+".f32le"),std::ios::binary);
  if(!file.read(reinterpret_cast<char*>(trace.data()),trace.size()*4) || file.peek()!=EOF)throw std::runtime_error("Wrong trace size");
  std::vector<float> raw;
  if(argc>=3){raw.resize(w*h*4);std::ifstream file(std::filesystem::path(argv[1])/(std::to_string(shape)+"-"+std::to_string(trial)+"-raw.f32le"),std::ios::binary);
   if(!file.read(reinterpret_cast<char*>(raw.data()),raw.size()*4) || file.peek()!=EOF)throw std::runtime_error("Wrong raw trace size");}
  const auto flow=ai_warp_fixture::flow(trial);
  const float scale[]={trial==3?-7.f:float(w)/480.f,trial==3?9.f:float(h)/48.f};
  for(unsigned i=0;i<w*h;++i){
   const float px=std::fma(trace[i*4],float(flow.width),-.5f),py=std::fma(trace[i*4+1],float(flow.height),-.5f);
   const int x=int(std::floor(px)),y=int(std::floor(py));
   for(unsigned c=0;c<2;++c){
    auto at=[&](int xx,int yy){return flow.values[std::clamp(yy,0,int(flow.height)-1)*flow.row_stride+std::clamp(xx,0,int(flow.width)-1)*2+c];};
    const float a=at(x,y),b=at(x+1,y),d=at(x,y+1),e=at(x+1,y+1),expected=trace[i*4+2+c];++total;
    for(unsigned mode=0;mode<258;++mode){
     float fx=px-float(x),fy=py-float(y);unsigned quant=mode>=20?1:mode/4;
     if(quant){float n=quant<=2?256.f:quant==3?512.f:1024.f;
      fx=std::floor(fx*n+(quant==2?0.f:.5f))/n;fy=std::floor(fy*n+(quant==2?0.f:.5f))/n;}
     float value;
     if(mode==257){
      if(!panostitchkit::internal::sampleMetalFloatInteger({a,b,d,e},unsigned(fx*256),unsigned(fy*256),value))
       throw std::runtime_error("Integer sampler input/output outside verified domain");
     }
     else if(mode==256){
      const double inputs[]={a,b,d,e};
      const double weights[]={(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy};
      int exponent=-1022;
      for(unsigned k=0;k<4;++k)if(inputs[k]!=0 && weights[k]!=0){
       int inputExponent,weightExponent;std::frexp(inputs[k],&inputExponent);std::frexp(weights[k],&weightExponent);
       exponent=std::max(exponent,inputExponent+weightExponent-1);
      }
      if(exponent==-1022)exponent=0;
      double accumulator=0;for(unsigned k=0;k<4;++k)accumulator+=std::trunc(std::ldexp(inputs[k]*weights[k],39-exponent));
      const double exact=std::ldexp(accumulator,exponent-39);
      value=float(exact);const float neighbor=std::nextafter(value,double(value)<exact?INFINITY:-INFINITY);
      if((double(value)+double(neighbor))*.5==exact && std::abs(neighbor)>std::abs(value))value=neighbor;
      if(value==0)value=0;
     }
     else if(mode>=192){
      const double terms[]={double(a)*(1-fx)*(1-fy),double(b)*fx*(1-fy),double(d)*(1-fx)*fy,double(e)*fx*fy};
      double magnitude=0,positive=0,negative=0;
      for(double term:terms){magnitude=std::max(magnitude,std::abs(term));positive+=std::max(term,0.);negative-=std::min(term,0.);}
      if(mode>=224)magnitude=std::max(positive,negative);
      int exponent;std::frexp(magnitude,&exponent);
      const int precision=23+int((mode-192)%32);
      double accumulator=0;for(double term:terms)accumulator+=std::trunc(std::ldexp(term,precision-exponent));
      const double exact=std::ldexp(accumulator,exponent-precision);
      value=float(exact);const float neighbor=std::nextafter(value,double(value)<exact?INFINITY:-INFINITY);
      if((double(value)+double(neighbor))*.5==exact && std::abs(neighbor)>std::abs(value))value=neighbor;
      if(value==0)value=0;
     }
     else if(mode>=160){
      int exponent;std::frexp(std::max({std::abs(a),std::abs(b),std::abs(d),std::abs(e)}),&exponent);
      const double terms[]={double(a)*(1-fx)*(1-fy),double(b)*fx*(1-fy),double(d)*(1-fx)*fy,double(e)*fx*fy};
      double accumulator=0;for(double term:terms)accumulator+=std::trunc(std::ldexp(term,42-exponent));
      double exact=std::ldexp(accumulator,exponent-42);int resultExponent;std::frexp(exact,&resultExponent);
      const int precision=25+int(mode-160)/2;const double shifted=std::ldexp(exact,precision-resultExponent);
      const double integral=mode&1?std::copysign(std::floor(std::abs(shifted)+.5),shifted):std::nearbyint(shifted);
      exact=std::ldexp(integral,resultExponent-precision);
      value=float(exact);const float neighbor=std::nextafter(value,double(value)<exact?INFINITY:-INFINITY);
      if((double(value)+double(neighbor))*.5==exact && std::abs(neighbor)>std::abs(value))value=neighbor;
      if(value==0)value=0;
     }
     else if(mode>=128){
      int exponent;std::frexp(std::max({std::abs(a),std::abs(b),std::abs(d),std::abs(e)}),&exponent);
      const int precision=int(mode)-128+23;
      const double terms[]={double(a)*(1-fx)*(1-fy),double(b)*fx*(1-fy),double(d)*(1-fx)*fy,double(e)*fx*fy};
      double accumulator=0;for(double term:terms)accumulator+=std::trunc(std::ldexp(term,precision-exponent));
      const double exact=std::ldexp(accumulator,exponent-precision);
      value=float(exact);const float neighbor=std::nextafter(value,double(value)<exact?INFINITY:-INFINITY);
      if((double(value)+double(neighbor))*.5==exact && std::abs(neighbor)>std::abs(value))value=neighbor;
      if(value==0)value=0;
     }
     else if(mode>=96){
      int exponent;std::frexp(std::max({std::abs(a),std::abs(b),std::abs(d),std::abs(e)}),&exponent);
      const int precision=int(mode)-96+23;
      const double exact=(double(a)*(1-fx)+double(b)*fx)*(1-fy)+(double(d)*(1-fx)+double(e)*fx)*fy;
      const double shifted=std::ldexp(exact,precision-exponent);
      const double quantized=std::ldexp(std::copysign(std::ceil(std::abs(shifted)),shifted),exponent-precision);
      value=float(quantized);const float neighbor=std::nextafter(value,double(value)<quantized?INFINITY:-INFINITY);
      if((double(value)+double(neighbor))*.5==quantized && std::abs(neighbor)>std::abs(value))value=neighbor;
      if(value==0)value=0;
     }
     else if(mode>=32){
      int exponent;std::frexp(std::max({std::abs(a),std::abs(b),std::abs(d),std::abs(e)}),&exponent);
      const int precision=int((mode-32)%32)+23;
      auto aligned=[&](float v){const double shifted=std::ldexp(double(v),precision-exponent);return std::ldexp(mode>=64?std::copysign(std::ceil(std::abs(shifted)),shifted):std::trunc(shifted),exponent-precision);};
      const double exact=(aligned(a)*(1-fx)+aligned(b)*fx)*(1-fy)+(aligned(d)*(1-fx)+aligned(e)*fx)*fy;
      value=float(exact);const float neighbor=std::nextafter(value,double(value)<exact?INFINITY:-INFINITY);
      if((double(value)+double(neighbor))*.5==exact && std::abs(neighbor)>std::abs(value))value=neighbor;
     }
     else if(mode>=28){
      auto rounded=[](double exact,bool away){float v=float(exact);float other=std::nextafter(v,double(v)<exact?INFINITY:-INFINITY);
       if(away && (double(v)+double(other))*.5==exact && std::abs(other)>std::abs(v))v=other;return v;};
      const float top=rounded(double(a)*(1-fx)+double(b)*fx,mode&1),bottom=rounded(double(d)*(1-fx)+double(e)*fx,mode&1);
      value=rounded(double(top)*(1-fy)+double(bottom)*fy,mode&2);
     }
     else if(mode>=20){double exact=(double(a)*(1-fx)+double(b)*fx)*(1-fy)+(double(d)*(1-fx)+double(e)*fx)*fy;
      value=float(exact);
      if(mode>=24){float neighbor=std::nextafter(value,double(value)<exact?INFINITY:-INFINITY);
       if((double(value)+double(neighbor))*.5==exact){
        if(mode==24)value=std::max(value,neighbor);
        if(mode==25)value=std::abs(value)>std::abs(neighbor)?value:neighbor;
        if(mode==26)value=std::min(value,neighbor);
        if(mode==27)value=std::abs(value)<std::abs(neighbor)?value:neighbor;
       }
      }
      if(mode==20 && double(value)>exact)value=std::nextafter(value,-INFINITY);
      if(mode==21 && std::abs(double(value))>std::abs(exact))value=std::nextafter(value,0.f);
      if(mode==22 && double(value)<exact)value=std::nextafter(value,INFINITY);
      if(mode==23 && std::abs(double(value))<std::abs(exact))value=std::nextafter(value,std::copysign(INFINITY,value));
     }
     else if(mode%4==0){float top=std::fma(b-a,fx,a),bottom=std::fma(e-d,fx,d);value=std::fma(bottom-top,fy,top);}
     else if(mode%4==1){float top=std::fma(b,fx,a*(1-fx)),bottom=std::fma(e,fx,d*(1-fx));value=std::fma(bottom,fy,top*(1-fy));}
     else if(mode%4==2){float aa=(1-fx)*(1-fy),bb=fx*(1-fy),dd=(1-fx)*fy,ee=fx*fy;value=std::fma(ee,e,std::fma(dd,d,std::fma(bb,b,aa*a)));}
     else value=float((double(a)*(1-fx)+double(b)*fx)*(1-fy)+(double(d)*(1-fx)+double(e)*fx)*fy);
     if(argc>=3 && mode==unsigned(argc==4?std::atoi(argv[3]):25) && std::memcmp(&value,&raw[i*4+c],4))residuals<<shape<<','<<trial<<','<<i<<','<<c<<','<<a<<','<<b<<','<<d<<','<<e<<','<<fx<<','<<fy<<','<<value<<','<<raw[i*4+c]<<'\n';
     value*=scale[c];match[mode]+=std::memcmp(&value,&expected,4)==0;largest[mode]=std::max(largest[mode],std::abs(value-expected));
    }
   }
  }
 }
 for(unsigned mode=0;mode<258;++mode)std::cout<<"mode="<<mode<<" matching_values="<<match[mode]<<" total="<<total<<" max_abs="<<largest[mode]<<'\n';
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

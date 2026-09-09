// Verify integer filtering against local, independently measured Metal CSVs.
#include "../src/internal/metal_float_sampler.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <stdexcept>
int main(int argc,char** argv)try{
 if(argc<2)throw std::runtime_error("Pass measured sampler CSV files");
 std::size_t total=0,mismatches=0,rejected=0;
 for(int fileIndex=1;fileIndex<argc;++fileIndex){
  std::ifstream file(argv[fileIndex]);std::string line;
  if(!std::getline(file,line) || line!="exponent,gap,pattern,a,b,c,d,fx,fy,pixel,normalized")throw std::runtime_error("Invalid CSV header");
  std::size_t count=0;
  while(std::getline(file,line)){
   std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);double fields[11];
   for(auto& field:fields)if(!(row>>field) || !std::isfinite(field))throw std::runtime_error("Invalid CSV value");
   std::string trailing;if(row>>trailing)throw std::runtime_error("Trailing CSV fields");
   const float expected=float(fields[9]),normalized=float(fields[10]);
   if(std::memcmp(&expected,&normalized,4))throw std::runtime_error("Coordinate controls differ");
   const double fx=fields[7]*256,fy=fields[8]*256;
   if(fx<0 || fx>256 || fy<0 || fy>256 || fx!=std::floor(fx) || fy!=std::floor(fy))throw std::runtime_error("Non-q8 weight");
   float actual=0;
   const bool accepted=panostitchkit::internal::sampleMetalFloatInteger(
       {float(fields[3]),float(fields[4]),float(fields[5]),float(fields[6])},unsigned(fx),unsigned(fy),actual);
   rejected+=!accepted;mismatches+=accepted && std::memcmp(&actual,&expected,4)!=0;++count;
  }
  if(!count || !file.eof())throw std::runtime_error("Empty or unreadable CSV");
  total+=count;std::cout<<argv[fileIndex]<<" samples="<<count<<'\n';
 }
 std::cout<<"total="<<total<<" mismatches="<<mismatches<<" rejected="<<rejected<<'\n';
 return mismatches || rejected?1:0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}

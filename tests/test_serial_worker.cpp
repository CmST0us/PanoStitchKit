#include "../src/internal/serial_worker.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>
int main()try{
 using namespace panostitchkit::internal;
 std::vector<int> events;std::thread::id job,finalizer;
 const auto caller=std::this_thread::get_id();
 {
  SerialWorker worker([&]{finalizer=std::this_thread::get_id();events.push_back(3);});
  auto first=worker.submit([&]{job=std::this_thread::get_id();events.push_back(1);return 7;});
  auto second=worker.submit([&]{events.push_back(2);throw std::runtime_error("expected");});
  if(first.get()!=7)throw std::runtime_error("Result lost");
  try{second.get();throw std::logic_error("Exception lost");}catch(const std::runtime_error&){}
 }
 if(events!=std::vector<int>({1,2,3}) || job!=finalizer || finalizer==caller)throw std::runtime_error("Finalizer thread/order differs");
 std::cout<<"Serial worker finalizer: ordered, worker-affine, after failed task passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

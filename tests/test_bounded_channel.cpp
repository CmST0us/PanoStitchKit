#include "../src/internal/bounded_channel.hpp"
#include <future>
#include <iostream>
#include <thread>
#include <vector>
using panostitchkit::internal::BoundedChannel;
static void require(bool value){if(!value)throw std::runtime_error("Channel check failed");}
int main()try{
    // Capacity 1 forces backpressure while preserving every item and draining
    // the final queued item after producer EOF.
    BoundedChannel<std::unique_ptr<int>> ordered(1);
    std::thread producer([&]{
        for(int i=0;i<10000;++i)ordered.push(std::make_unique<int>(i));
        ordered.close();
    });
    std::vector<int> values;
    while(auto item=ordered.pop())values.push_back(**item);
    producer.join();
    require(values.size()==10000);
    for(int i=0;i<10000;++i)require(values[i]==i);
    require(!ordered.push(std::make_unique<int>(1)));
    // A downstream failure must wake a producer blocked by a full buffer and
    // an upstream failure must wake a consumer waiting for another frame.
    BoundedChannel<int> full(1),empty(1);
    full.push(1);
    auto push=std::async(std::launch::async,[&]{return full.push(2);});
    auto pop=std::async(std::launch::async,[&]{return empty.pop();});
    full.cancel();empty.cancel();
    require(!push.get() && !pop.get() && !full.pop());
    std::cout<<"bounded channel: ordering, EOF, ownership and cancellation passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

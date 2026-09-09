#include "../src/internal/dma_buf_identity.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

using panostitchkit::DmaBufImage;
using panostitchkit::DmaBufPixelFormat;
using panostitchkit::internal::sameDmaBufImageIdentity;
namespace {
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
DmaBufImage descriptor(){
    DmaBufImage image;
    // Fake borrowed fd: this helper does not issue syscalls or access pixels.
    image.fd=41;image.width=16;image.height=8;image.stride_bytes=128;
    image.storage_height=16;image.size_bytes=8192;image.format=DmaBufPixelFormat::nv12;
    image.lease=std::make_shared<int>(1);return image;
}
template<class Change>void rejectChange(const DmaBufImage& base,Change change){
    auto other=base;change(other);
    require(other.validate().ok(),"Field comparison fixture must remain valid");
    require(!sameDmaBufImageIdentity(base,other)&&!sameDmaBufImageIdentity(other,base),"Changed identity accepted");
}
}
int main()try{
    const auto base=descriptor();const auto copy=base;
    require(sameDmaBufImageIdentity(base,copy),"Copied descriptor rejected");
    rejectChange(base,[](auto& x){++x.fd;});
    rejectChange(base,[](auto& x){x.width+=2;});
    rejectChange(base,[](auto& x){x.height+=2;});
    rejectChange(base,[](auto& x){x.stride_bytes+=64;});
    rejectChange(base,[](auto& x){x.storage_height+=2;});
    rejectChange(base,[](auto& x){x.size_bytes+=64;});
    rejectChange(base,[](auto& x){x.format=DmaBufPixelFormat::nv15;});
    rejectChange(base,[](auto& x){x.format=DmaBufPixelFormat::rgba8;});
    // A reused fd with a newly retained allocation is a different frame buffer.
    rejectChange(base,[](auto& x){x.lease=std::make_shared<int>(1);});

    int storage=0;
    auto first=base,second=base;
    first.lease=std::shared_ptr<void>(&storage,[](void*){});
    second.lease=std::shared_ptr<void>(&storage,[](void*){});
    require(first.lease==second.lease,"Expected same raw lease pointer");
    require(!sameDmaBufImageIdentity(first,second),"Distinct control blocks at the same pointer accepted");
    second.lease=std::shared_ptr<void>(first.lease,first.lease.get());
    require(sameDmaBufImageIdentity(first,second),"Equivalent owning alias rejected");

    auto owner=std::make_shared<std::array<int,2>>();
    first.lease=std::shared_ptr<void>(owner,&(*owner)[0]);
    second.lease=std::shared_ptr<void>(owner,&(*owner)[1]);
    require(!sameDmaBufImageIdentity(first,second),"Different aliases of one owner accepted");
    first.lease=std::shared_ptr<void>(std::shared_ptr<void>{},&storage);
    second=first;
    require(first.lease&&first.lease.use_count()==0,"Expected non-owning alias fixture");
    require(!first.validate(),"Lease without an ownership control block passed validation");
    require(!sameDmaBufImageIdentity(first,second),"Lease without an ownership control block accepted");

    for(unsigned invalid=0;invalid<4;++invalid){
        auto bad=base;
        if(invalid==0)bad.fd=-1;
        if(invalid==1)bad.lease.reset();
        if(invalid==2)bad.storage_height=1;
        if(invalid==3)bad.size_bytes=1;
        // Identity comparison runs after public input validation; it does not
        // revalidate geometry or storage on the hot path.
        require(!bad.validate(),"Invalid DMA descriptor passed validation");
    }
    require(!sameDmaBufImageIdentity(DmaBufImage{},DmaBufImage{}),"Empty descriptors accepted");
    // A value snapshot retains the old allocation after the producer drops it.
    std::weak_ptr<void> weak;
    {
        auto original=descriptor();weak=original.lease;
        const auto retained=original;
        original.lease.reset();
        require(!weak.expired(),"Snapshot did not retain allocation ownership");
        require(sameDmaBufImageIdentity(retained,retained),"Retained snapshot stopped matching");
    }
    require(weak.expired(),"Snapshot leaked allocation ownership");
    std::cout<<"DMA identity: layout, recycled fd/pointer, shared ownership, invalid descriptors and retention passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

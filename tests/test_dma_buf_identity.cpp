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

    auto afbc=base;
    afbc.format=DmaBufPixelFormat::afbc_yuv420_10bit;
    afbc.width=afbc.height=32;afbc.storage_width=afbc.storage_height=64;
    afbc.stride_bytes=80;afbc.crop_left=afbc.crop_top=4;afbc.size_bytes=65536;
    require(afbc.validate().ok(),"Valid cropped AFBC rejected");
    rejectChange(afbc,[](auto& x){x.crop_top+=2;});
    rejectChange(afbc,[](auto& x){x.crop_left+=2;});
    rejectChange(afbc,[](auto& x){x.storage_width+=16;x.stride_bytes+=20;});
    rejectChange(afbc,[](auto& x){x.storage_height+=16;});
    for(unsigned invalid=0;invalid<8;++invalid){
        auto bad=afbc;
        if(invalid==0)bad.storage_width=0;
        if(invalid==1)bad.storage_height=63;
        if(invalid==2)bad.crop_top=34;
        if(invalid==3)bad.crop_left=34;
        if(invalid==4)++bad.crop_top;
        if(invalid==5)--bad.stride_bytes;
        if(invalid==6)bad.size_bytes=8447; // 16 headers + 16 sparse bodies need 8448.
        if(invalid==7)bad.storage_width=0xffffffffU;
        require(!bad.validate(),"Invalid compressed layout accepted");
    }
    afbc.size_bytes=8448;require(afbc.validate().ok(),"Minimum AFBC allocation rejected");
    afbc.width=afbc.height=3840;afbc.storage_width=3840;afbc.storage_height=3856;
    afbc.stride_bytes=4800;afbc.crop_left=0;afbc.crop_top=4;afbc.size_bytes=30539520;
    require(afbc.validate().ok(),"Actual MPP AFBC allocation rejected");
    --afbc.size_bytes;require(!afbc.validate(),"Truncated actual AFBC allocation accepted");
    for(unsigned field=0;field<3;++field){
        auto bad=base;
        if(field==0)bad.storage_width=64;
        if(field==1)bad.crop_left=2;
        if(field==2)bad.crop_top=2;
        require(!bad.validate(),"Linear format accepted AFBC-only metadata");
    }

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

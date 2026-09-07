// Source-only inventory of camera temperatures, including tracks without IMU.
#include "panostitchkit/video_metadata.hpp"
#include <mach-o/dyld.h>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <cstring>
#include <algorithm>

void requireNoPrivateRuntime() {
    for (unsigned i=0;i<_dyld_image_count();++i) {
        const std::string path=_dyld_get_image_name(i);
        for (const auto* marker : {"DJI Studio.app", "DualStitcher", "libdInfer", "ml_fis.framework"})
            if(path.find(marker)!=std::string::npos)throw std::runtime_error("Private runtime loaded: "+path);
    }
}
int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("Usage: OSV");
    requireNoPrivateRuntime();
    const auto parsed=panostitchkit::readDjiVideoMetadata(argv[1]);
    if(!parsed)throw std::runtime_error(parsed.status().message);
    const auto& metadata=parsed.value();
    struct Track {std::size_t count=0;std::set<unsigned> streams;float min=0,max=0;};
    std::map<std::size_t,Track> tracks;
    for(const auto& t:metadata.sensor_temperature_frames){
        auto& track=tracks[t.metadata_track];
        if(!track.count)track.min=track.max=t.value;
        track.min=std::min(track.min,t.value);track.max=std::max(track.max,t.value);
        ++track.count;track.streams.insert(t.stream_id);
    }
    std::size_t checked=0;
    for(const auto& imu:metadata.imu_frames)if(imu.sensor_temperature){
        bool found=false;
        for(const auto& t:metadata.sensor_temperature_frames){
            if(t.metadata_track!=imu.metadata_track||t.metadata_sample!=imu.metadata_sample||t.frame_sequence!=imu.frame_sequence||t.frame_timestamp!=imu.frame_timestamp)continue;
            if(std::memcmp(&t.value,&*imu.sensor_temperature,4))throw std::runtime_error("IMU and camera temperature disagree");
            found=true;break;
        }
        if(!found)throw std::runtime_error("IMU temperature missing from camera samples");
        ++checked;
    }
    for(const auto& [id,t]:tracks){std::cout<<"track="<<id<<" samples="<<t.count<<" min="<<t.min<<" max="<<t.max<<" streams=";for(auto stream:t.streams)std::cout<<stream<<",";std::cout<<'\n';}
    std::map<std::size_t,std::vector<const panostitchkit::VideoExposureFrame*>> exposures;
    for(const auto& e:metadata.exposure_frames)exposures[e.metadata_track].push_back(&e);
    std::size_t exposureMatches=0;
    for(const auto& imu:metadata.imu_frames)if(imu.frame_header_present&&imu.exposure_time_present){
        const auto& records=exposures.at(imu.metadata_track);
        auto it=std::find_if(records.begin(),records.end(),[&](const auto* e){
            return e->metadata_sample==imu.metadata_sample&&e->frame_sequence==imu.frame_sequence&&e->frame_timestamp==imu.frame_timestamp;
        });
        if(it==records.end()||(*it)->exposure_time!=imu.exposure_time)throw std::runtime_error("IMU exposure missing or different");
        ++exposureMatches;
    }
    for(const auto& [id,records]:exposures) {
        std::cout<<"exposure_track="<<id<<" samples="<<records.size()<<" first_timestamp="<<records.front()->frame_timestamp<<" last_timestamp="<<records.back()->frame_timestamp<<'\n';
        const auto timeline=panostitchkit::VideoTemperatureTimeline::fromMetadata(metadata,id);
        if(!timeline||!timeline.value().valid())throw std::runtime_error("Invalid source temperature timeline");
        std::size_t index=0;
        for(const auto& t:metadata.sensor_temperature_frames)if(t.metadata_track==id){
            const float actual=timeline.value().atIndex(index);
            if(std::memcmp(&actual,&t.value,4))throw std::runtime_error("Source temperature ordinal differs");
            const auto offset=(records[index]->frame_timestamp-records.front()->frame_timestamp)/1000U;
            const float timed=timeline.value().atTimeMilliseconds(offset);
            if(std::memcmp(&timed,&t.value,4))throw std::runtime_error("Source temperature time query differs");
            ++index;
        }
        std::cout<<"source_timeline_track="<<id<<" exact_queries="<<index*2U<<'\n';
    }
    std::cout<<"camera_exposure_samples="<<metadata.exposure_frames.size()<<" imu_exposure_matches="<<exposureMatches<<'\n';
    requireNoPrivateRuntime();
    std::cout<<"camera_temperature_samples="<<metadata.sensor_temperature_frames.size()<<" imu_temperature_matches="<<checked<<" private_libraries=0\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

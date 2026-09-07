#pragma once

#include "panostitchkit/video_metadata.hpp"
#include <stdexcept>

// Synthetic calibration/temperature fixture; never applied by the SDK itself.
// Matches PSK_ORACLE_TEMPERATURE in the pinned native rolling-mesh oracle.
inline void applyTemperatureFixture1211(panostitchkit::DjiVideoMetadata& metadata) {
    if (!metadata.calibration || metadata.metadata_track_indices.size() != 2)
        throw std::runtime_error("Temperature fixture requires two selected tracks");
    auto& c = *metadata.calibration;
    c.master.calibration_temperature = c.slave.calibration_temperature = 25;
    c.master.temperature_compensation_enabled = c.slave.temperature_compensation_enabled = true;
    c.master.temperature_compensation_k = 0.0001;
    c.slave.temperature_compensation_k = 0.0002;
    for (std::size_t ordinal=0; ordinal<2; ++ordinal) {
        std::size_t index=0;
        for (auto& t : metadata.sensor_temperature_frames)
            if (t.metadata_track == metadata.metadata_track_indices[ordinal]) {
                t.value = ordinal ? float(40+index%7) : float(35+index%11);
                ++index;
            }
        if (!index) throw std::runtime_error("Missing fixture temperature records");
    }
}

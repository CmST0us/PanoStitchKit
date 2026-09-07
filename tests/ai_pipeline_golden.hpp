// 1.2.11 native resize/fusion/temporal/MPS/edge sequence.
#pragma once
#include <cstdint>
namespace ai_pipeline_fixture {
inline constexpr unsigned widths[]={480,601,960},heights[]={48,60,96};
inline constexpr std::uint64_t hashes[3][2][4]={
{{UINT64_C(0x27ac49941627c944),UINT64_C(0x843e445e32b43780),UINT64_C(0x2ad674c77a4c765f),UINT64_C(0x3475f888a3fd0305),},{UINT64_C(0x27ac49941627c944),UINT64_C(0x843e445e32b43780),UINT64_C(0x152deb0af530e860),UINT64_C(0x76baf9fbd2a4231b),},},
{{UINT64_C(0x540a4a2c9f3afb62),UINT64_C(0xb201e3a9a716e9c7),UINT64_C(0xc8816049da3fbf37),UINT64_C(0x1a99391025fd1fb5),},{UINT64_C(0x540a4a2c9f3afb62),UINT64_C(0xcee363fbed5181d6),UINT64_C(0x57e03b1d8ffe9562),UINT64_C(0xf4720ff42726cca6),},},
{{UINT64_C(0xcfb68a51c4d63161),UINT64_C(0xf4f6138bcf704607),UINT64_C(0xbfeec60c2cb16e64),UINT64_C(0x9cd92ea35ecaddf),},{UINT64_C(0xcfb68a51c4d63161),UINT64_C(0x5cecfcadb099716b),UINT64_C(0xd4fb24990ef0d2f1),UINT64_C(0x4ce853fcb37c32eb),},},
};
}

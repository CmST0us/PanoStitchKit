// Native DJI Studio 1.2.11 edgeProcess and initMps output hashes.
#pragma once
#include <cstdint>
namespace ai_temporal_fixture {
inline constexpr std::uint64_t edge_hashes[3][4]={
{UINT64_C(0x87ce241b7c955441),UINT64_C(0xb7248ffdd63f7eea),UINT64_C(0x5bc46b831d47632c),UINT64_C(0xb92cb2125ce3725d),},
{UINT64_C(0x38a16fd24f80fab),UINT64_C(0xa3e6a8f13f8f50ce),UINT64_C(0x8edc73c47ce8b79e),UINT64_C(0x2a546303089be13a),},
{UINT64_C(0x807a8574b2fc231d),UINT64_C(0x3cfdacb103397260),UINT64_C(0x7e823f95b4792f05),UINT64_C(0xe2bc194320040214),},
};
inline constexpr std::uint64_t finish_hashes[3][4]={
{UINT64_C(0xd2a411f6150c73d9),UINT64_C(0x4c7eb2253b5c1f9),UINT64_C(0x324a828f7d2be9fc),UINT64_C(0x716b8240eeb4a25e),},
{UINT64_C(0x145cee44ec83e3e5),UINT64_C(0xf755397c09e749e5),UINT64_C(0x59b324d57f4636ec),UINT64_C(0x1962720e1abb8c01),},
{UINT64_C(0xc9009661192f91f6),UINT64_C(0x8c3860e3bf868236),UINT64_C(0xde576126928f4c26),UINT64_C(0x4ae7025613b10c94),},
};
}

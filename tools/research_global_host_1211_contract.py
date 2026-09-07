#!/usr/bin/env python3
"""Read-only pinned DJIStudio global-render call-site audit (research only)."""
import hashlib
import json
import struct
import sys
from pathlib import Path

EXPECTED = '110c08c42b221c91a5c77b43868916790e67a340440dc72a30c0337c14854c0e'
blob = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(blob).hexdigest() != EXPECTED:
    raise SystemExit('Wrong DJIStudio 1.2.11 build 28782 binary')
magic, count = struct.unpack_from('>II', blob)
if magic == 0xcafebabe:
    slices = [struct.unpack_from('>IIIII', blob, 8 + n * 20) for n in range(count)]
    arm = next(s for s in slices if s[0] == 0x100000c)
    blob = blob[arm[2]:arm[2] + arm[3]]
if struct.unpack_from('<I', blob)[0] != 0xfeedfacf:
    raise SystemExit('Expected arm64 Mach-O')
segments = []
offset = 32
for _ in range(struct.unpack_from('<I', blob, 16)[0]):
    command, size = struct.unpack_from('<II', blob, offset)
    if command == 0x19:
        segments.append(struct.unpack_from('<QQQQ', blob, offset + 24))
    offset += size

def file_offset(address):
    for vm, _, start, length in segments:
        if vm <= address < vm + length:
            return start + address - vm
    raise ValueError(hex(address))

def selector(address):
    target = struct.unpack_from('<Q', blob, file_offset(address))[0]
    start = file_offset(target)
    return blob[start:blob.index(b'\0', start)].decode()

# Selector references recovered from the corresponding __objc_stubs loads.
refs = {
    'render': 0x103caebe8,
    'intra_frame_flag': 0x103caf118,
    'inter_frame_flag': 0x103caf110,
}
result = {key: selector(value) for key, value in refs.items()}
assert result['render'] == 'rotateEisCylinderTextureTo:inCylinderTexture:rotateMatrix:eisAndHorizontalMatrix:'
# Pinned call-site words: source arguments retained in x19/x20; two float2
# dimensions uploaded as eight bytes at fragment indices 1 and 2.
expected_words = {
    # Valid innate metadata path: getInnateMeta(240), returned at sp+0x130.
    0x10225a688: 0x9104c3e8,
    0x10225a68c: 0x52801e01,
    0x10225a690: 0x941408ab,
    # Metadata+0x230 -> sp+0x360 -> sp+0x5f0 (temporary+0x230).
    0x10225a888: 0xad5a87e0,
    0x10225a890: 0x3d817fe1,
    # Temporary is assigned into context+0x140; the assignment preserves 0x230.
    0x10225ade0: 0x910502a0,
    0x10225ade4: 0x910f03e1,
    0x10225ade8: 0x94000290,
    0x10225ba04: 0x3dc08e82,
    0x10225ba10: 0xad110a61,
    # setupVertex copies that metadata to sp+0xb0, preserving offset 0x230.
    0x102340f5c: 0x9102c3e0,
    0x102340f60: 0x91050281,
    0x102340f64: 0x97fbc893,
    0x10223334c: 0x3dc08e82,
    0x102233358: 0xad110a61,
    # Width/height are then passed to initCylinderRotate.
    0x102340f68: 0xb942e3e0,
    0x102340f6c: 0xb942e7e1,
    0x102340f90: 0x94006dda,
    0x10234ab90: 0xaa0203f3,  # destination x2 -> x19
    0x10234ab8c: 0xaa0303f4,  # source x3 -> x20
    0x10234af7c: 0xfd000be0,  # destination dimensions -> sp+0x10
    0x10234afa0: 0xfd0007e0,  # source dimensions -> sp+0x8
    0x10234afc0: 0x52800103,  # eight bytes
    0x10234afc4: 0x52800024,  # fragment index 1
    0x10234afd4: 0x52800103,
    0x10234afd8: 0x52800044,  # fragment index 2
}
for address, word in expected_words.items():
    assert struct.unpack_from('<I', blob, file_offset(address))[0] == word, hex(address)
result.update(binary_sha256=EXPECTED, destination_dimensions_fragment_buffer=1,
              source_dimensions_fragment_buffer=2, byte_count=8,
              scope='Static pinned call-site audit; no frame execution or pixel parity proof')
if len(sys.argv) > 2:
    expected_tonal = '92d691cdaeac59fb6137cabfab00d2f9fbee1bf59df769819695aa35a2cba9d7'
    blob = Path(sys.argv[2]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_tonal:
        raise SystemExit('Wrong 1.2.11 MltTonalEnhance binary')
    magic, count = struct.unpack_from('>II', blob)
    if magic == 0xcafebabe:
        slices = [struct.unpack_from('>IIIII', blob, 8 + n * 20) for n in range(count)]
        arm = next(item for item in slices if item[0] == 0x100000c)
        blob = blob[arm[2]:arm[2] + arm[3]]
    assert struct.unpack_from('<I', blob)[0] == 0xfeedfacf
    segments = []
    offset = 32
    for _ in range(struct.unpack_from('<I', blob, 16)[0]):
        command, size = struct.unpack_from('<II', blob, offset)
        if command == 0x19:
            segments.append(struct.unpack_from('<QQQQ', blob, offset + 24))
        offset += size
    # Valid metadata branch saves argument w1 and writes width, signed width/2.
    for address, word in {
        0xc6b8: 0xaa0803f3,
        0xc74c: 0xaa0103f5,
        0xca48: 0xb9023275,
        0xca4c: 0x0b557ea8,
        0xca50: 0x13017d08,
        0xca54: 0xb9023668,
    }.items():
        assert struct.unpack_from('<I', blob, file_offset(address))[0] == word, hex(address)
    result.update(tonal_sha256=expected_tonal,
                  valid_innate_global_grid=[240, 120],
                  metadata_grid_offset='0x230/0x234',
                  pano_context_grid_offset='0x370/0x374',
                  scope='Pinned static valid-innate host mapping; no full-frame execution proof')
print(json.dumps(result, ensure_ascii=False, indent=2))

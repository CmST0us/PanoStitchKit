#!/usr/bin/env python3
"""Pinned producer-to-renderer selection audit, not an end-to-end render test."""
import hashlib
import json
import pathlib
import subprocess
import sys
import struct

bundle = pathlib.Path(sys.argv[1])
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
if digest != "c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f":
    raise SystemExit("Unrecognized native bundle")

def audit(start, end, checks):
    output = subprocess.check_output([
        "xcrun", "llvm-objdump", "-d", "--start-address="+hex(start),
        "--stop-address="+hex(end), str(bundle)], text=True)
    for check in checks:
        if check not in output:
            raise SystemExit("Missing selection evidence: " + check)

audit(0x10015589c, 0x1001558c0, [
    "cmp\tw20, #0x0", "ccmp\tw19, #0x1, #0x0, eq",
    "and\tw9, w8, w10", "mov\tw24, #0x4"])
audit(0x1001565c0, 0x1001565c4, ["str\tw24, [x19, #0x138]"])
audit(0x10025305c, 0x100253070, ["ldr\tw24, [x0, #0x138]"])
audit(0x100253214, 0x10025321c, ["cmp\tw24, #0x4", "b.eq\t0x100253254"])
audit(0x100253254, 0x100253278, ["initWithPanoContext:", "setRenderPipeline:"])
audit(0x100230768, 0x1002309bc, [
    "setStitcher:", "initEisCpuMaskWithPanoContext:",
    "initEisCpuCylinderWithPanoContext:", "initEisCylinderRotateWithPanoContext:"])
audit(0x1001563c4, 0x100156478, [
    "str\tw8, [x19, #0x90]", "stp\td1, d0, [x19, #0x98]",
    "stp\txzr, xzr, [x19, #0xa8]", "stur\tq0, [x19, #0xb8]"])
audit(0x10015667c, 0x1001566c0, [
    "str\tw8, [x19, #0x430]", "str\tw8, [x19, #0x448]",
    "str\td0, [x19, #0x440]", "str\tw8, [x19, #0x458]",
    "stur\tq0, [x19, #0x64]"])
audit(0x10025e470, 0x10025e498, [
    "ldr\tw8, [x23, #0x458]", "cmp\tw8, #0x3",
    "ldrb\tw10, [x23, #0x414]", "mov\tw10, #0x3",
    "csel\tx9, x10, x9, ne", "cmp\tw8, #0x5"])
audit(0x100254c14, 0x100254cb0, [
    "ldrb\tw8, [x0, #0x3d0]", "ldr\tw21, [x0, #0x460]",
    "ldr\tw8, [x0, #0x138]", "cmp\tw8, #0x4",
    "sub\tw21, w9, w8", "cmp\tw21, #0x1",
    "mov\tx21, x20", "mov\tx20, x24"])
audit(0x1001553e4, 0x100155440, [
    "cmp\tw0, #0x0", "cset\tw8, eq", "str\tw8, [sp, #0x10c]",
    "str\twzr, [sp, #0x10c]"])
audit(0x1001566ac, 0x1001566b4, ["ldr\tw8, [sp, #0x10c]", "str\tw8, [x19, #0x460]"])
audit(0x100156e30, 0x100156e70, [
    "getEisMatrixForDirectionLock:", "getEisMatrixIdentity",
    "mov\tx1, #0x0", "getFrameMetaEx", "getEisMatrixWithFrameMeta:"])
audit(0x100156c7c, 0x100156ca0, [
    "setEisFrameMeta:", "modifyEisFrameMetaAbsoluteIndex:"])
audit(0x10015720c, 0x100157258, [
    "setIntraFrameStabilize:", "setInterFrameStabilize:"])
audit(0x10000ac80, 0x10000ac90, ["mov\tw2, #0x1"])
audit(0x1001572b8, 0x1001572d4, ["mov\tx2, x0", "setStitcherColorAdjust:"])
audit(0x1001563a8, 0x1001563c4, ["mov\tw0, #0x740", "mov\tw1, #0x740", "PanoContextC2Ev"])
# Keep the producer domain explicit: this address belongs to DNG, not video.
symbols = subprocess.check_output(["nm", "-n", str(bundle)], text=True)
if "00000001001586ac t __ZL31process_pano_dng_image_internal" not in symbols:
    raise SystemExit("DNG producer boundary changed")
indirect = subprocess.check_output(["otool", "-Iv", str(bundle)], text=True)
if not any("0x000000010032c7b0" in line and "_bzero" in line for line in indirect.splitlines()):
    raise SystemExit("Extractor context zero-initialization binding changed")
audit(0x100159418, 0x100159444, [
    "mov\tw8, #0x1", "strb\tw8, [x20, #0x710]",
    "mov\tw8, #0x8d76", "cmp\tw0, w8", "cset\tw8, eq",
    "strb\tw8, [x20, #0x6f9]"])
audit(0x100230908, 0x10023094c, [
    "ldrb\tw8, [x20, #0x6f9]", "ldrb\tw8, [x20, #0x710]",
    "mov\tw5, #0x71", "mov\tw3, #0xf00", "mov\tw4, #0x870"])
binary=bundle.read_bytes()
offset=32
dimensions=None
for _ in range(struct.unpack_from("<I",binary,16)[0]):
    command,size=struct.unpack_from("<II",binary,offset)
    if command==0x19:
        va,_,file_offset,file_size=struct.unpack_from("<QQQQ",binary,offset+24)
        if va<=0x10036bc70 and 0x10036bc80<=va+file_size:
            dimensions=struct.unpack_from("<4i",binary,file_offset+0x10036bc70-va)
    offset+=size
if dimensions!=(3840,1920,3840,3840):
    raise SystemExit("Producer dimension constants differ")
print(json.dumps({
    "version": "1.2.11-build28782", "bundle_sha256": digest,
    "extractor_producer_condition": {
        "sidedata.spherical OR input_cylinder_image": 0,
        "effective_output_type": 1, "getInnateMetaValid": True},
    "context_type_offset": "0x138", "context_type": 4,
    "pipeline_setup_address": "0x100230768",
    "extractor_context_initialization": "0x740 bytes zeroed at 0x1001563b8 before constructor; video does not set DNG flags",
    "dng_producer_0x100159418": {"context_0x710": 1,
        "context_0x6f9": "out_tex_format == 0x8d76"},
    "cylinder_allocation": "both flags equal 1: twice eye width by eye width, format 0x71; otherwise 3840x2160, context format",
    "producer_dimension_constants": dimensions,
    "inner_method_selection": "context type 5 -> raw method 2; otherwise ml_stitcher byte -> HP method 3; otherwise type 3 -> AI method 1; otherwise method 0",
    "renderer_eye_swap": "if texture1 exists and metadata-valid byte == 1: type 4 swaps when context int 0x460 == 0; other types swap when it == 1",
    "eye_order_flag": "producer product == ProductName::kProductName_10_1_0 -> context 0x460 = 1; otherwise 0",
    "producer_eis_order": ["set current EisFrameMeta and absolute index",
        "set physical quaternion intervals and derolling level",
        "direction-lock -> lock matrix; liveview -> identity; otherwise getFrameMeta(0) -> getEisMatrixWithFrameMeta",
        "set intra-frame and inter-frame stabilization properties"],
    "geometry": {"0x90":"int separate-input flag", "0x98":"double eye width",
                 "0xa0":"double eye height", "0xb8":"double output width",
                 "0xc0":"double output height"},
    "scope": "static producer selection and pipeline stages; renderer not instantiated",
}, indent=2))

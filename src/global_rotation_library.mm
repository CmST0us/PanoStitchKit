#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string>
#include "psk_global_rotation_metallib.hpp"

namespace panostitchkit {
// Returns a retained library; the caller owns the release. Only embedded,
// project-built AIR is used. There is no filesystem/App lookup or fallback.
void* createSourceGlobalRotationLibrary(void* device, std::string& error) {
    auto bytes = dispatch_data_create(psk_global_rotation_metallib,
        sizeof(psk_global_rotation_metallib), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError* native_error = nil;
    id<MTLLibrary> library = [(id<MTLDevice>)device newLibraryWithData:bytes error:&native_error];
    dispatch_release(bytes);
    if (!library) {
        const char* detail = native_error.localizedDescription.UTF8String;
        error = detail ? detail : "Unable to load embedded global AIR";
    }
    return (void*)library;
}
}

// Export MetalKit's encoded red channel for source-only PanoRect resources.
#import <Foundation/Foundation.h>
#import <MetalKit/MetalKit.h>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc, char** argv) { @autoreleasepool {
    if (argc != 3) return 2;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    MTKTextureLoader* loader = [[MTKTextureLoader alloc] initWithDevice:device];
    NSError* error = nil;
    id<MTLTexture> texture = [loader newTextureWithContentsOfURL:
        [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]]
        options:@{MTKTextureLoaderOptionSRGB:@NO,
                  MTKTextureLoaderOptionTextureStorageMode:@0} error:&error];
    if (!texture || (texture.pixelFormat != MTLPixelFormatBGRA8Unorm &&
                     texture.pixelFormat != MTLPixelFormatRGBA8Unorm &&
                     texture.pixelFormat != MTLPixelFormatR8Unorm)) {
        std::cerr << "Unsupported mask texture: " << (texture ? texture.pixelFormat : 0) << '\n';
        return 1;
    }
    const unsigned channels = texture.pixelFormat == MTLPixelFormatR8Unorm ? 1 : 4;
    std::vector<unsigned char> bytes(texture.width * texture.height * channels);
    [texture getBytes:bytes.data() bytesPerRow:texture.width * channels
        fromRegion:MTLRegionMake2D(0,0,texture.width,texture.height) mipmapLevel:0];
    std::ofstream output(argv[2], std::ios::binary);
    const unsigned red = texture.pixelFormat == MTLPixelFormatBGRA8Unorm ? 2 : 0;
    for (std::size_t i = 0; i < texture.width * texture.height; ++i)
        output.put(static_cast<char>(bytes[i * channels + red]));
    std::cout << texture.width << 'x' << texture.height << '\n';
    return output ? 0 : 1;
}}

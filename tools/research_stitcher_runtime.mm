// DJI Studio DualStitcher Objective-C ABI 研究工具。
//
// 本文件刻意不进入正式构建：它只加载本机安装的目标 framework，枚举公开给
// Objective-C runtime 的类、方法、实例变量和属性，用于建立端到端产品 oracle。
// PanoStitchKit 正式库本身不链接或加载 DJI 代码。

#import <Foundation/Foundation.h>
#import <objc/runtime.h>

#include <dlfcn.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr const char* kDefaultFramework =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/DualStitcher";

void printMethods(Class object_class, bool class_methods) {
    Class inspected = class_methods ? object_getClass(object_class) : object_class;
    unsigned int count = 0;
    Method* methods = class_copyMethodList(inspected, &count);
    std::cout << (class_methods ? "classMethods" : "instanceMethods")
              << "(" << count << "):\n";
    for (unsigned int index = 0; index < count; ++index) {
        const SEL selector = method_getName(methods[index]);
        const char* encoding = method_getTypeEncoding(methods[index]);
        std::cout << "  " << (class_methods ? '+' : '-') << '['
                  << class_getName(object_class) << ' '
                  << sel_getName(selector) << "] "
                  << (encoding == nullptr ? "<null>" : encoding) << '\n';
    }
    std::free(methods);
}

void printIvars(Class object_class) {
    unsigned int count = 0;
    Ivar* ivars = class_copyIvarList(object_class, &count);
    std::cout << "ivars(" << count << "), instanceSize="
              << class_getInstanceSize(object_class) << ":\n";
    for (unsigned int index = 0; index < count; ++index) {
        const char* name = ivar_getName(ivars[index]);
        const char* encoding = ivar_getTypeEncoding(ivars[index]);
        std::cout << "  +0x" << std::hex << ivar_getOffset(ivars[index])
                  << std::dec << ' '
                  << (name == nullptr ? "<null>" : name) << " : "
                  << (encoding == nullptr ? "<null>" : encoding) << '\n';
    }
    std::free(ivars);
}

void printProperties(Class object_class) {
    unsigned int count = 0;
    objc_property_t* properties = class_copyPropertyList(object_class, &count);
    std::cout << "properties(" << count << "):\n";
    for (unsigned int index = 0; index < count; ++index) {
        std::cout << "  " << property_getName(properties[index]) << " : "
                  << property_getAttributes(properties[index]) << '\n';
    }
    std::free(properties);
}

void printClass(const char* name) {
    Class object_class = objc_getClass(name);
    if (object_class == Nil) {
        std::cout << "class " << name << " not found\n";
        return;
    }
    std::cout << "\n== " << name << " ==\n";
    printIvars(object_class);
    printProperties(object_class);
    printMethods(object_class, false);
    printMethods(object_class, true);
}

void printFrameworkClasses() {
    unsigned int count = 0;
    Class* classes = objc_copyClassList(&count);
    std::cout << "\n== DualStitcher framework classes ==\n";
    for (unsigned int index = 0; index < count; ++index) {
        const char* image_name = class_getImageName(classes[index]);
        if (image_name == nullptr ||
            std::string(image_name).find("DualStitcher.framework") ==
                std::string::npos) {
            continue;
        }
        std::cout << "  " << class_getName(classes[index]) << '\n';
    }
    std::free(classes);
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* framework = argc > 1 ? argv[1] : kDefaultFramework;
        void* image = dlopen(framework, RTLD_NOW | RTLD_LOCAL);
        if (image == nullptr) {
            std::cerr << "无法加载 DualStitcher: " << dlerror() << '\n';
            return EXIT_FAILURE;
        }

        printFrameworkClasses();
        printClass("DualStitcher");
        printClass("Stitcher");
        printClass("SunGlarePass");

        dlclose(image);
        return EXIT_SUCCESS;
    }
}

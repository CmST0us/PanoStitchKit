/*
 * Metal.framework 的 C 入口。
 *
 * <Metal/MTLDevice.h> 是 Objective-C 头文件，C 模式下无法解析；这里按其 C ABI
 * 声明唯一用到的函数：返回值是 +1 引用计数的 id<MTLDevice>（ns_returns_retained），
 * 以不透明指针表示。
 */
void *MTLCreateSystemDefaultDevice(void);

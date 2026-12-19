// test_residency_counter.m -- exercise a real MTLResidencySet and print what the counter library should see.
// Build: clang -arch arm64 -fobjc-arc -framework Metal -framework Foundation -o test_residency_counter test_residency_counter.m
// Run:   DYLD_INSERT_LIBRARIES=./residency_counter.dylib ./test_residency_counter     (expects add=8 rm=4 commit=2 req=1 end=1; the log line follows within ~6 s)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

int main(void) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
    d.initialCapacity = 16;
    NSError* err = nil;
    id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:d error:&err];
    if (!set) { printf("no residency set: %s\n", err.localizedDescription.UTF8String); return 2; }
    printf("set class chain:");
    for (Class c = object_getClass(set); c; c = class_getSuperclass(c)) printf(" %s", class_getName(c));
    printf("\n");
    id<MTLBuffer> b[8];
    for (int i = 0; i < 8; i++) b[i] = [dev newBufferWithLength:(4u << 20) options:MTLResourceStorageModePrivate];
    for (int i = 0; i < 8; i++) [set addAllocation:b[i]];
    [set commit];
    for (int i = 0; i < 4; i++) [set removeAllocation:b[i]];
    [set commit];
    [set requestResidency];
    [set endResidency];
    printf("calls made: add=8 rm=4 commit=2 req=1 end=1; waiting for the reporter...\n");
    fflush(stdout);
    sleep(7);
    char path[64];
    snprintf(path, sizeof path, "/tmp/residency_counter_%d.log", getpid());
    printf("log %s:\n", path);
    char cmd[128];
    snprintf(cmd, sizeof cmd, "cat %s", path);
    system(cmd);
  }
  return 0;
}

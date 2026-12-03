// ane_bonded_warmup.m
// Minimal once-per-boot warmup for dual-ANE M6+ (H18+) Macs running Core AI / MPSGraph
// models compiled with MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 (bonded-only HWX).
//
// Loads a dual-variant (mode 0) Core ML .mlmodelc via AppleNeuralEngine.framework
// (resolved dynamically with dlopen; no private SDK headers required) and runs the
// 4-stage sequence proven to transition H1xANELoadBalancer into bonded dispatch on
// stock Full Security macOS 27.3 (26C5047e and 26C5056a):
//   1. aned evaluate, qos default (21)
//   2. direct evaluate, qos default (21)
//   3. mapIOSurfaces(cacheInference: YES) -> aned evaluate +map, qos default (21)
//   4. direct +map, qos userInteractive (33)
//
// Build:
//   xcrun clang -O2 -fobjc-arc -framework Foundation -framework IOSurface \
//     -o bin/ane_bonded_warmup src/ane_bonded_warmup.m
//
// Usage:
//   MPSGRAPH_ANE_BONDED_COMPILE_MODE=0 ./bin/ane_bonded_warmup <warmup_mlp.mlmodelc> [iters_per_stage]

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <stdlib.h>
#import <string.h>

static mach_timebase_info_data_t g_tb;
static double to_us(uint64_t ticks) {
    return (double)ticks * g_tb.numer / g_tb.denom / 1e3;
}

#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static NSUInteger tensorBytes(NSString *type) {
    NSRegularExpression *re = [NSRegularExpression
        regularExpressionWithPattern:@"tensor<(\\w+), \\[([0-9, ]+)\\]>"
                             options:0
                               error:nil];
    NSTextCheckingResult *m = [re firstMatchInString:type
                                             options:0
                                               range:NSMakeRange(0, type.length)];
    if (!m) return 0;
    NSString *dt = [type substringWithRange:[m rangeAtIndex:1]];
    NSUInteger n = 1;
    for (NSString *d in [[type substringWithRange:[m rangeAtIndex:2]]
            componentsSeparatedByString:@","]) {
        n *= (NSUInteger)d.integerValue;
    }
    NSUInteger elem = ([dt isEqualToString:@"fp32"] || [dt isEqualToString:@"int32"])
                          ? 4
                          : ([dt isEqualToString:@"fp16"] ? 2 : 1);
    return n * elem;
}

static IOSurfaceRef makeSurface(NSUInteger bytes) {
    bytes = bytes * 4 + (1u << 20);  // ANE row-padding headroom
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth : @(bytes),
        (id)kIOSurfaceHeight : @1,
        (id)kIOSurfaceBytesPerElement : @1,
        (id)kIOSurfaceBytesPerRow : @(bytes),
        (id)kIOSurfaceAllocSize : @(bytes),
        (id)kIOSurfacePixelFormat : @0,
    });
}

static void fillSurface16(IOSurfaceRef s, uint16_t val) {
    IOSurfaceLock(s, 0, NULL);
    uint16_t *p = IOSurfaceGetBaseAddress(s);
    size_t n = IOSurfaceGetAllocSize(s) / 2;
    for (size_t i = 0; i < n; i++) p[i] = val;
    IOSurfaceUnlock(s, 0, NULL);
}

static size_t countNonZero(IOSurfaceRef s) {
    IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
    const uint8_t *p = IOSurfaceGetBaseAddress(s);
    size_t n = IOSurfaceGetAllocSize(s), nz = 0;
    for (size_t i = 0; i < n; i++) nz += (p[i] != 0);
    IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
    return nz;
}

static int cmpDouble(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

typedef BOOL (^EvalBlock)(NSError **);

static BOOL runStage(const char *label, int preheat, int iters,
                     IOSurfaceRef outSurf, EvalBlock fn, double *outMedianUs) {
    fillSurface16(outSurf, 0);
    NSError *err = nil;
    for (int i = 0; i < preheat; i++) {
        if (!fn(&err)) {
            fprintf(stderr, "  %-34s FAILED during warmup %d: %s\n",
                    label, i, (err.localizedDescription ?: @"(no error)").UTF8String);
            return NO;
        }
    }
    double *ts = (double *)malloc(sizeof(double) * (size_t)iters);
    if (!ts) return NO;
    for (int i = 0; i < iters; i++) {
        uint64_t t0 = mach_absolute_time();
        if (!fn(&err)) {
            fprintf(stderr, "  %-34s FAILED at iter %d: %s\n",
                    label, i, (err.localizedDescription ?: @"(no error)").UTF8String);
            free(ts);
            return NO;
        }
        ts[i] = to_us(mach_absolute_time() - t0);
    }
    qsort(ts, (size_t)iters, sizeof(double), cmpDouble);
    double med = ts[iters / 2];
    double p10 = ts[iters / 10];
    double p90 = ts[(iters * 9) / 10];
    size_t nz = countNonZero(outSurf);
    printf("  %-34s median %8.1f us  p10 %8.1f  p90 %8.1f  (%d+%d calls, %s)\n",
           label, med, p10, p90, preheat, iters, nz ? "out ok" : "ZERO OUTPUT");
    fflush(stdout);
    if (outMedianUs) *outMedianUs = med;
    free(ts);
    return nz > 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        mach_timebase_info(&g_tb);
        if (argc < 2) {
            fprintf(stderr, "Usage: %s <warmup_mlp.mlmodelc> [iters_per_stage]\n", argv[0]);
            return 2;
        }
        NSString *dir = @(argv[1]);
        int iters = (argc >= 3) ? atoi(argv[2]) : 25;
        if (iters < 5) iters = 5;
        int preheat = 20;

        void *aneHandle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
            RTLD_NOW);
        if (!aneHandle) {
            fprintf(stderr, "ERROR: unable to load AppleNeuralEngine.framework: %s\n", dlerror());
            return 1;
        }

        Class DI = NSClassFromString(@"_ANEDeviceInfo");
        Class QM = NSClassFromString(@"_ANEQoSMapper");
        unsigned numANEs = MSG(unsigned, Class, SEL)(DI, @selector(numANEs));
        unsigned numCores = MSG(unsigned, Class, SEL)(DI, @selector(numANECores));
        const char *arch = [MSG(id, Class, SEL)(DI, @selector(aneArchitectureType)) UTF8String];
        const char *build = [MSG(id, Class, SEL)(DI, @selector(buildVersion)) UTF8String];
        printf("[warmup] device: %u ANEs, %u cores, arch %s, macOS build %s\n",
               numANEs, numCores, arch ?: "?", build ?: "?");
        if (numANEs < 2) {
            printf("[warmup] single-ANE device (%u ANE) - dual-ANE warmup not applicable.\n", numANEs);
            return 0;
        }

        unsigned qosUI = MSG(unsigned, Class, SEL)(QM, @selector(aneUserInteractiveTaskQoS));
        unsigned qosDef = MSG(unsigned, Class, SEL)(QM, @selector(aneDefaultTaskQoS));

        NSError *err = nil;
        NSString *milPath = [dir stringByAppendingPathComponent:@"model.mil"];
        NSString *wPath = [dir stringByAppendingPathComponent:@"weights/weight.bin"];
        NSString *mil = [NSString stringWithContentsOfFile:milPath encoding:NSUTF8StringEncoding error:&err];
        NSData *wb = [NSData dataWithContentsOfFile:wPath];
        if (!mil) {
            fprintf(stderr, "ERROR: cannot read %s: %s\n",
                    milPath.UTF8String, (err.localizedDescription ?: @"?").UTF8String);
            return 1;
        }

        // Parse input and output tensor byte sizes from model.mil.
        NSRegularExpression *sigRe = [NSRegularExpression
            regularExpressionWithPattern:@"func main<\\w+>\\((.*)\\) \\{" options:0 error:nil];
        NSTextCheckingResult *sigM = [sigRe firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)];
        if (!sigM) { fprintf(stderr, "ERROR: failed to parse MIL main signature\n"); return 1; }
        NSString *params = [mil substringWithRange:[sigM rangeAtIndex:1]];
        NSRegularExpression *tRe = [NSRegularExpression
            regularExpressionWithPattern:@"tensor<\\w+, \\[[0-9, ]+\\]> \\w+" options:0 error:nil];
        NSUInteger inBytes = tensorBytes([params substringWithRange:[tRe firstMatchInString:params options:0 range:NSMakeRange(0, params.length)].range]);

        NSRegularExpression *outRe = [NSRegularExpression
            regularExpressionWithPattern:@"\\} -> \\(([^)]*)\\);" options:0 error:nil];
        NSString *outName = [[[mil substringWithRange:[[outRe firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]]
            componentsSeparatedByString:@", "] firstObject];
        NSRegularExpression *declRe = [NSRegularExpression
            regularExpressionWithPattern:[NSString stringWithFormat:@"(tensor<\\w+, \\[[0-9, ]+\\]>) %@ = ", outName]
                                 options:0 error:nil];
        NSUInteger outBytes = tensorBytes([mil substringWithRange:[[declRe firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]]);

        Class D = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class IM = NSClassFromString(@"_ANEInMemoryModel");
        Class AR = NSClassFromString(@"_ANERequest");
        Class AIO = NSClassFromString(@"_ANEIOSurfaceObject");
        Class C = NSClassFromString(@"_ANEClient");

        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *weights = wb ? @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : wb}} : @{};
        id desc = MSG(id, Class, SEL, id, id, id)(D, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
        id mdl = MSG(id, Class, SEL, id)(IM, @selector(inMemoryModelWithDescriptor:), desc);
        NSString *hx = MSG(id, id, SEL)(mdl, @selector(hexStringIdentifier));
        NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
        [NSFileManager.defaultManager createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
                                withIntermediateDirectories:YES
                                                 attributes:nil
                                                      error:nil];
        [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        if (wb) [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        // Compile with default (mode 0) options so both single-ANE and bonded variants exist.
        uint64_t t0 = mach_absolute_time();
        if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(compileWithQoS:options:error:), qosDef, @{}, &err)) {
            fprintf(stderr, "ERROR: ANE compile failed: %s\n", err.description.UTF8String);
            return 1;
        }
        if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(loadWithQoS:options:error:), qosDef, @{}, &err)) {
            fprintf(stderr, "ERROR: ANE load failed: %s\n", err.description.UTF8String);
            return 1;
        }
        printf("[warmup] mode-0 compile+load %.0f ms (in %lu B, out %lu B)\n",
               to_us(mach_absolute_time() - t0) / 1e3, (unsigned long)inBytes, (unsigned long)outBytes);

        IOSurfaceRef inSurf = makeSurface(inBytes);
        IOSurfaceRef outSurf = makeSurface(outBytes);
        fillSurface16(inSurf, 0x3C00);  // 1.0 in FP16
        id inObj = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), inSurf);
        id outObj = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), outSurf);
        id req = MSG(id, Class, SEL, id, id, id, id, id, id, id)(
            AR, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[ inObj ], @[ @0 ], @[ outObj ], @[ @0 ], nil, nil, @0);
        id client = MSG(id, Class, SEL)(C, @selector(sharedConnection));
        id model = MSG(id, id, SEL)(mdl, @selector(model));

        EvalBlock viaAned = ^BOOL(NSError **e) {
            return MSG(BOOL, id, SEL, unsigned, id, id, NSError **)(
                mdl, @selector(evaluateWithQoS:options:request:error:), qosDef, @{}, req, e);
        };
        EvalBlock directDef = ^BOOL(NSError **e) {
            return MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(
                client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), model, @{}, req, qosDef, e);
        };
        EvalBlock directUI = ^BOOL(NSError **e) {
            return MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(
                client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), model, @{}, req, qosUI, e);
        };

        double m1 = 0, m2 = 0, m3 = 0, m4 = 0;
        BOOL ok = YES;
        ok = ok && runStage("1. aned evaluate, qos default", preheat, iters, outSurf, viaAned, &m1);
        ok = ok && runStage("2. direct, qos default", preheat, iters, outSurf, directDef, &m2);

        if (ok) {
            BOOL mapped = MSG(BOOL, id, SEL, id, BOOL, NSError **)(
                mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &err);
            printf("[warmup] mapIOSurfaces(cacheInference: YES) -> %s\n", mapped ? "ok" : "FAILED");
            ok = ok && mapped;
        }
        ok = ok && runStage("3. aned evaluate +map, qos default", preheat, iters, outSurf, viaAned, &m3);
        ok = ok && runStage("4. direct +map, qos userInteractive", preheat, iters, outSurf, directUI, &m4);

        // Clean unload.
        MSG(BOOL, id, SEL, unsigned, NSError **)(mdl, @selector(unloadWithQoS:error:), qosDef, &err);
        CFRelease(inSurf);
        CFRelease(outSurf);

        if (!ok) {
            fprintf(stderr, "[warmup] FAILED\n");
            return 1;
        }
        printf("[warmup] complete: stage1=%.1f us -> stage4=%.1f us (total %d evals)\n",
               m1, m4, 4 * (preheat + iters));
        return 0;
    }
}

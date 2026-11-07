// Bind only the metal-cpp metadata used by this runtime. The umbrella
// implementation registers roughly two thousand unused class/selector and
// constant bindings when the library loads. These definitions follow the
// pinned headers in third_party/metal-cpp; they call public Objective-C APIs
// and do not create a Metal device. A new unbound wrapper fails at link time.
#include <Foundation/Foundation.hpp>
#include <Metal/MTLDevice.hpp>

#define MA_CLASS(symbol) \
    void* s_k##symbol = objc_lookUpClass(#symbol)
#define MA_SELECTOR(accessor, name) \
    SEL s_k##accessor = sel_registerName(name)

namespace MTL::Private::Class {
MA_CLASS(MTLBinaryArchiveDescriptor);
MA_CLASS(MTLComputePipelineDescriptor);
// Optional residency integrations use this public Metal descriptor.
MA_CLASS(MTLResidencySetDescriptor);
} // namespace MTL::Private::Class

namespace MTL::Private::Selector {
MA_SELECTOR(GPUEndTime, "GPUEndTime");
MA_SELECTOR(GPUStartTime, "GPUStartTime");
MA_SELECTOR(allocatedSize, "allocatedSize");
MA_SELECTOR(commandBuffer, "commandBuffer");
MA_SELECTOR(commit, "commit");
MA_SELECTOR(computeCommandEncoder, "computeCommandEncoder");
MA_SELECTOR(contents, "contents");
MA_SELECTOR(dispatchThreadgroups_threadsPerThreadgroup_, "dispatchThreadgroups:threadsPerThreadgroup:");
MA_SELECTOR(endEncoding, "endEncoding");
MA_SELECTOR(error, "error");
MA_SELECTOR(gpuAddress, "gpuAddress");
MA_SELECTOR(hazardTrackingMode, "hazardTrackingMode");
MA_SELECTOR(length, "length");
MA_SELECTOR(maxBufferLength, "maxBufferLength");
MA_SELECTOR(maxTotalThreadsPerThreadgroup, "maxTotalThreadsPerThreadgroup");
MA_SELECTOR(newBinaryArchiveWithDescriptor_error_, "newBinaryArchiveWithDescriptor:error:");
MA_SELECTOR(newBufferWithBytesNoCopy_length_options_deallocator_, "newBufferWithBytesNoCopy:length:options:deallocator:");
MA_SELECTOR(newBufferWithLength_options_, "newBufferWithLength:options:");
MA_SELECTOR(newCommandQueue, "newCommandQueue");
MA_SELECTOR(newComputePipelineStateWithDescriptor_options_reflection_error_, "newComputePipelineStateWithDescriptor:options:reflection:error:");
MA_SELECTOR(newComputePipelineStateWithFunction_error_, "newComputePipelineStateWithFunction:error:");
MA_SELECTOR(newFunctionWithName_, "newFunctionWithName:");
MA_SELECTOR(newLibraryWithData_error_, "newLibraryWithData:error:");
MA_SELECTOR(registryID, "registryID");
MA_SELECTOR(setBinaryArchives_, "setBinaryArchives:");
MA_SELECTOR(setBuffer_offset_atIndex_, "setBuffer:offset:atIndex:");
MA_SELECTOR(setBytes_length_atIndex_, "setBytes:length:atIndex:");
MA_SELECTOR(setComputeFunction_, "setComputeFunction:");
MA_SELECTOR(setComputePipelineState_, "setComputePipelineState:");
MA_SELECTOR(setUrl_, "setUrl:");
MA_SELECTOR(status, "status");
MA_SELECTOR(storageMode, "storageMode");
MA_SELECTOR(threadExecutionWidth, "threadExecutionWidth");
MA_SELECTOR(useResources_count_usage_, "useResources:count:usage:");
MA_SELECTOR(waitUntilCompleted, "waitUntilCompleted");
// Keep the small optional residency and command-timing integration surface.
MA_SELECTOR(addAllocation_, "addAllocation:");
MA_SELECTOR(endResidency, "endResidency");
MA_SELECTOR(kernelEndTime, "kernelEndTime");
MA_SELECTOR(kernelStartTime, "kernelStartTime");
MA_SELECTOR(newResidencySetWithDescriptor_error_, "newResidencySetWithDescriptor:error:");
MA_SELECTOR(requestResidency, "requestResidency");
MA_SELECTOR(setInitialCapacity_, "setInitialCapacity:");
MA_SELECTOR(supportsFamily_, "supportsFamily:");
} // namespace MTL::Private::Selector

namespace NS::Private::Class {
MA_CLASS(NSArray);
MA_CLASS(NSAutoreleasePool);
MA_CLASS(NSProcessInfo);
MA_CLASS(NSString);
MA_CLASS(NSURL);
} // namespace NS::Private::Class

namespace NS::Private::Selector {
MA_SELECTOR(UTF8String, "UTF8String");
MA_SELECTOR(processInfo, "processInfo");
MA_SELECTOR(operatingSystemVersionString, "operatingSystemVersionString");
MA_SELECTOR(alloc, "alloc");
MA_SELECTOR(arrayWithObject_, "arrayWithObject:");
MA_SELECTOR(count, "count");
MA_SELECTOR(fileURLWithPath_, "fileURLWithPath:");
MA_SELECTOR(init, "init");
MA_SELECTOR(localizedDescription, "localizedDescription");
MA_SELECTOR(objectAtIndex_, "objectAtIndex:");
MA_SELECTOR(release, "release");
MA_SELECTOR(retain, "retain");
MA_SELECTOR(stringWithCString_encoding_, "stringWithCString:encoding:");
// supportsFamily uses metal-cpp's safe-message availability check.
MA_SELECTOR(methodSignatureForSelector_, "methodSignatureForSelector:");
MA_SELECTOR(respondsToSelector_, "respondsToSelector:");
} // namespace NS::Private::Selector

#undef MA_SELECTOR
#undef MA_CLASS

// Public framework entry points behind the two metal-cpp free functions.
extern "C" MTL::Device* MTLCreateSystemDefaultDevice();
extern "C" NS::Array* MTLCopyAllDevices();

MTL::Device* MTL::CreateSystemDefaultDevice() { return ::MTLCreateSystemDefaultDevice(); }
NS::Array* MTL::CopyAllDevices() { return ::MTLCopyAllDevices(); }

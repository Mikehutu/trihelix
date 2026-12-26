//! Zero-SDK pure-Zig Vulkan 1.3 compute runtime for AMD Radeon 890M (RDNA 3.5 WMMA).
//!
//! Dynamically loads Windows `vulkan-1.dll` at runtime (zero Vulkan SDK / ROCm / HIP deps)
//! and drives hardware 16x16x16 FP16->FP32 `VK_KHR_cooperative_matrix` GEMMs directly over
//! `trihelix`'s native IRON INT4 and Planar `Q8_BF16` memory layouts using:
//!   - `VK_KHR_buffer_device_address` (64-bit GPU pointers in push constants, zero descriptor sets)
//!   - `VK_EXT_external_memory_host` (zero-copy GPU access to existing host / mmap / HRX buffers)
//!   - Async command-buffer submission so Radeon 890M runs concurrently with XDNA 2 NPU & Zen 5 CPU!

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const q4 = @import("qwen4_ops.zig");
const vk_spv = @import("vk_spv.zig");

pub const is_windows = hrx.is_windows;
pub const is_supported = hrx.is_supported;
const VK_CC: std.builtin.CallingConvention = if (is_windows) .winapi else .c;

// Minimal Vulkan 1.3 + KHR/EXT ABI definitions (exact Khronos C ABI for x86_64 Windows)
const VkResult = i32;
const VK_SUCCESS: VkResult = 0;
const VkBool32 = u32;
const VkFlags = u32;
const VkDeviceSize = u64;
const VkDeviceAddress = u64;

const VkInstance = ?*anyopaque;
const VkPhysicalDevice = ?*anyopaque;
const VkDevice = ?*anyopaque;
const VkQueue = ?*anyopaque;
const VkCommandPool = ?*anyopaque;
const VkCommandBuffer = ?*anyopaque;
const VkFence = u64;
const VkBuffer = u64;
const VkDeviceMemory = u64;
const VkShaderModule = u64;
const VkPipelineLayout = u64;
const VkPipeline = u64;
const VkPipelineCache = u64;
const VkDescriptorSetLayout = u64;

pub const VK_NULL_HANDLE: u64 = 0;

// Structure types (sType)
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1000060000;
const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: u32 = 1000072008;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: u32 = 49;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1000244001;
const VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: u32 = 1000178000;
const VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT: u32 = 1000178001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: u32 = 1000178002;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO: u32 = 1000225001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1000506000;

// Flags
const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x00000002;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x00000001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x00000002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x00000004;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x00000008;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x00000001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x00000002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x00000020;
const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x00020000;
const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x00000002;
const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: VkFlags = 0x00000080;
const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT: VkFlags = 0x00000100;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x00000020;
const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkFlags = 0x00000002;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x00000002;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x00000001;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x00000800;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x00000020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x00000040;

const VkApplicationInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = (1 << 22) | (3 << 12), // Vulkan 1.3
};

const VkInstanceCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    pApplicationInfo: ?*const VkApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

const VkPhysicalDeviceProperties = extern struct {
    apiVersion: u32 = 0,
    driverVersion: u32 = 0,
    vendorID: u32 = 0,
    deviceID: u32 = 0,
    deviceType: u32 = 0,
    deviceName: [256]u8 = @splat(0),
    pipelineCacheUUID: [16]u8 = @splat(0),
    limits: [504]u8 = @splat(0),
    sparseProperties: [20]u8 = @splat(0),
};

const VkPhysicalDeviceProperties2 = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    pNext: ?*anyopaque = null,
    properties: VkPhysicalDeviceProperties = .{},
};

const VkPhysicalDeviceExternalMemoryHostPropertiesEXT = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
    pNext: ?*anyopaque = null,
    minImportedHostPointerAlignment: VkDeviceSize = 4096,
};

const VkExtensionProperties = extern struct {
    extensionName: [256]u8 = @splat(0),
    specVersion: u32 = 0,
};

const VkQueueFamilyProperties = extern struct {
    queueFlags: VkFlags = 0,
    queueCount: u32 = 0,
    timestampValidBits: u32 = 0,
    minImageTransferGranularity: [3]u32 = .{ 0, 0, 0 },
};

const VkMemoryType = extern struct {
    propertyFlags: VkFlags = 0,
    heapIndex: u32 = 0,
};

const VkMemoryHeap = extern struct {
    size: VkDeviceSize = 0,
    flags: VkFlags = 0,
};

const VkPhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32 = 0,
    memoryTypes: [32]VkMemoryType = @splat(.{}),
    memoryHeapCount: u32 = 0,
    memoryHeaps: [16]VkMemoryHeap = @splat(.{}),
};

const VkDeviceQueueCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueFamilyIndex: u32 = 0,
    queueCount: u32 = 1,
    pQueuePriorities: [*]const f32,
};

const VkPhysicalDeviceVulkan11Features = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    pNext: ?*anyopaque = null,
    storageBuffer16BitAccess: VkBool32 = 1,
    uniformAndStorageBuffer16BitAccess: VkBool32 = 0,
    storagePushConstant16: VkBool32 = 0,
    storageInputOutput16: VkBool32 = 0,
    multiview: VkBool32 = 0,
    multiviewGeometryShader: VkBool32 = 0,
    multiviewTessellationShader: VkBool32 = 0,
    variablePointersStorageBuffer: VkBool32 = 0,
    variablePointers: VkBool32 = 0,
    protectedMemory: VkBool32 = 0,
    samplerYcbcrConversion: VkBool32 = 0,
    shaderDrawParameters: VkBool32 = 0,
};

const VkPhysicalDeviceVulkan12Features = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    pNext: ?*anyopaque = null,
    samplerMirrorClampToEdge: VkBool32 = 0,
    drawIndirectCount: VkBool32 = 0,
    storageBuffer8BitAccess: VkBool32 = 1,
    uniformAndStorageBuffer8BitAccess: VkBool32 = 0,
    storagePushConstant8: VkBool32 = 0,
    shaderBufferInt64Atomics: VkBool32 = 0,
    shaderSharedInt64Atomics: VkBool32 = 0,
    shaderFloat16: VkBool32 = 1,
    shaderInt8: VkBool32 = 1,
    descriptorIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderSampledImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayNonUniformIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    descriptorBindingUniformBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingSampledImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUniformTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUpdateUnusedWhilePending: VkBool32 = 0,
    descriptorBindingPartiallyBound: VkBool32 = 0,
    descriptorBindingVariableDescriptorCount: VkBool32 = 0,
    runtimeDescriptorArray: VkBool32 = 0,
    samplerFilterMinmax: VkBool32 = 0,
    scalarBlockLayout: VkBool32 = 1,
    imagelessFramebuffer: VkBool32 = 0,
    uniformBufferStandardLayout: VkBool32 = 0,
    shaderSubgroupExtendedTypes: VkBool32 = 0,
    separateDepthStencilLayouts: VkBool32 = 0,
    hostQueryReset: VkBool32 = 0,
    timelineSemaphore: VkBool32 = 0,
    bufferDeviceAddress: VkBool32 = 1,
    bufferDeviceAddressCaptureReplay: VkBool32 = 0,
    bufferDeviceAddressMultiDevice: VkBool32 = 0,
    vulkanMemoryModel: VkBool32 = 1,
    vulkanMemoryModelDeviceScope: VkBool32 = 1,
    vulkanMemoryModelAvailabilityVisibilityChains: VkBool32 = 0,
    shaderOutputViewportIndex: VkBool32 = 0,
    shaderOutputLayer: VkBool32 = 0,
    subgroupBroadcastDynamicId: VkBool32 = 0,
};

const VkPhysicalDeviceVulkan13Features = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    pNext: ?*anyopaque = null,
    robustImageAccess: VkBool32 = 0,
    inlineUniformBlock: VkBool32 = 0,
    descriptorBindingInlineUniformBlockUpdateAfterBind: VkBool32 = 0,
    pipelineCreationCacheControl: VkBool32 = 0,
    privateData: VkBool32 = 0,
    shaderDemoteToHelperInvocation: VkBool32 = 0,
    shaderTerminateInvocation: VkBool32 = 0,
    subgroupSizeControl: VkBool32 = 1,
    computeFullSubgroups: VkBool32 = 1,
    synchronization2: VkBool32 = 0,
    textureCompressionASTC_HDR: VkBool32 = 0,
    shaderZeroInitializeWorkgroupMemory: VkBool32 = 0,
    dynamicRendering: VkBool32 = 0,
    shaderIntegerDotProduct: VkBool32 = 0,
    maintenance4: VkBool32 = 1,
};

const VkPhysicalDeviceCooperativeMatrixFeaturesKHR = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    pNext: ?*anyopaque = null,
    cooperativeMatrix: VkBool32 = 1,
    cooperativeMatrixRobustBufferAccess: VkBool32 = 0,
};

const VkPhysicalDeviceFeatures = extern struct {
    raw: [55]VkBool32 = @splat(0),
};

const VkPhysicalDeviceFeatures2 = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    pNext: ?*anyopaque = null,
    features: VkPhysicalDeviceFeatures = .{},
};

const VkDeviceCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueCreateInfoCount: u32 = 1,
    pQueueCreateInfos: [*]const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
    pEnabledFeatures: ?*const VkPhysicalDeviceFeatures = null,
};

const VkExternalMemoryBufferCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    handleTypes: VkFlags = 0,
};

const VkBufferCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    size: VkDeviceSize = 0,
    usage: VkFlags = 0,
    sharingMode: u32 = 0,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?[*]const u32 = null,
};

const VkMemoryRequirements = extern struct {
    size: VkDeviceSize = 0,
    alignment: VkDeviceSize = 0,
    memoryTypeBits: u32 = 0,
};

const VkMemoryAllocateFlagsInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    deviceMask: u32 = 0,
};

const VkImportMemoryHostPointerInfoEXT = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
    pNext: ?*const anyopaque = null,
    handleType: VkFlags = 0,
    pHostPointer: ?*anyopaque = null,
};

const VkMemoryHostPointerPropertiesEXT = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
    pNext: ?*anyopaque = null,
    memoryTypeBits: u32 = 0,
};

const VkMemoryAllocateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    allocationSize: VkDeviceSize = 0,
    memoryTypeIndex: u32 = 0,
};

const VkBufferDeviceAddressInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
    pNext: ?*const anyopaque = null,
    buffer: VkBuffer = VK_NULL_HANDLE,
};

const VkShaderModuleCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    codeSize: usize = 0,
    pCode: [*]const u32,
};

const VkPushConstantRange = extern struct {
    stageFlags: VkFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    offset: u32 = 0,
    size: u32 = 0,
};

const VkPipelineLayoutCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    setLayoutCount: u32 = 0,
    pSetLayouts: ?[*]const VkDescriptorSetLayout = null,
    pushConstantRangeCount: u32 = 1,
    pPushConstantRanges: ?[*]const VkPushConstantRange = null,
};

const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    requiredSubgroupSize: u32 = 32,
};

const VkPipelineShaderStageCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
    stage: VkFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    module: VkShaderModule = VK_NULL_HANDLE,
    pName: [*:0]const u8 = "main",
    pSpecializationInfo: ?*const anyopaque = null,
};

const VkComputePipelineCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    stage: VkPipelineShaderStageCreateInfo = .{},
    layout: VkPipelineLayout = VK_NULL_HANDLE,
    basePipelineHandle: VkPipeline = VK_NULL_HANDLE,
    basePipelineIndex: i32 = -1,
};

const VkCommandPoolCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    queueFamilyIndex: u32 = 0,
};

const VkCommandBufferAllocateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    commandPool: VkCommandPool = null,
    level: u32 = 0,
    commandBufferCount: u32 = 1,
};

const VkCommandBufferBeginInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    pInheritanceInfo: ?*const anyopaque = null,
};

const VkFenceCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
};

const VkSubmitInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?*const anyopaque = null,
    pWaitDstStageMask: ?*const VkFlags = null,
    commandBufferCount: u32 = 1,
    pCommandBuffers: [*]const VkCommandBuffer,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?*const anyopaque = null,
};

const VkMemoryBarrier = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    pNext: ?*const anyopaque = null,
    srcAccessMask: VkFlags = VK_ACCESS_SHADER_WRITE_BIT,
    dstAccessMask: VkFlags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
};

// Function pointer types (Windows stdcall / winapi = C on x86_64)
const PFN_vkGetInstanceProcAddr = *const fn (VkInstance, [*:0]const u8) callconv(VK_CC) ?*const anyopaque;
const PFN_vkCreateInstance = *const fn (*const VkInstanceCreateInfo, ?*const anyopaque, *VkInstance) callconv(VK_CC) VkResult;
const PFN_vkDestroyInstance = *const fn (VkInstance, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkEnumeratePhysicalDevices = *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(VK_CC) VkResult;
const PFN_vkGetPhysicalDeviceProperties2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties2) callconv(VK_CC) void;
const PFN_vkGetPhysicalDeviceMemoryProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceMemoryProperties) callconv(VK_CC) void;
const PFN_vkGetPhysicalDeviceQueueFamilyProperties = *const fn (VkPhysicalDevice, *u32, ?[*]VkQueueFamilyProperties) callconv(VK_CC) void;
const PFN_vkEnumerateDeviceExtensionProperties = *const fn (VkPhysicalDevice, ?[*:0]const u8, *u32, ?[*]VkExtensionProperties) callconv(VK_CC) VkResult;
const PFN_vkCreateDevice = *const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*const anyopaque, *VkDevice) callconv(VK_CC) VkResult;
const PFN_vkGetDeviceProcAddr = *const fn (VkDevice, [*:0]const u8) callconv(VK_CC) ?*const anyopaque;
const PFN_vkDestroyDevice = *const fn (VkDevice, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkGetDeviceQueue = *const fn (VkDevice, u32, u32, *VkQueue) callconv(VK_CC) void;
const PFN_vkCreateCommandPool = *const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*const anyopaque, *VkCommandPool) callconv(VK_CC) VkResult;
const PFN_vkDestroyCommandPool = *const fn (VkDevice, VkCommandPool, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkAllocateCommandBuffers = *const fn (VkDevice, *const VkCommandBufferAllocateInfo, [*]VkCommandBuffer) callconv(VK_CC) VkResult;
const PFN_vkCreateFence = *const fn (VkDevice, *const VkFenceCreateInfo, ?*const anyopaque, *VkFence) callconv(VK_CC) VkResult;
const PFN_vkDestroyFence = *const fn (VkDevice, VkFence, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkWaitForFences = *const fn (VkDevice, u32, [*]const VkFence, VkBool32, u64) callconv(VK_CC) VkResult;
const PFN_vkResetFences = *const fn (VkDevice, u32, [*]const VkFence) callconv(VK_CC) VkResult;
const PFN_vkCreateBuffer = *const fn (VkDevice, *const VkBufferCreateInfo, ?*const anyopaque, *VkBuffer) callconv(VK_CC) VkResult;
const PFN_vkDestroyBuffer = *const fn (VkDevice, VkBuffer, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkGetBufferMemoryRequirements = *const fn (VkDevice, VkBuffer, *VkMemoryRequirements) callconv(VK_CC) void;
const PFN_vkAllocateMemory = *const fn (VkDevice, *const VkMemoryAllocateInfo, ?*const anyopaque, *VkDeviceMemory) callconv(VK_CC) VkResult;
const PFN_vkFreeMemory = *const fn (VkDevice, VkDeviceMemory, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkBindBufferMemory = *const fn (VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) callconv(VK_CC) VkResult;
const PFN_vkMapMemory = *const fn (VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *?*anyopaque) callconv(VK_CC) VkResult;
const PFN_vkUnmapMemory = *const fn (VkDevice, VkDeviceMemory) callconv(VK_CC) void;
const PFN_vkGetBufferDeviceAddress = *const fn (VkDevice, *const VkBufferDeviceAddressInfo) callconv(VK_CC) VkDeviceAddress;
const PFN_vkGetMemoryHostPointerPropertiesEXT = *const fn (VkDevice, VkFlags, *const anyopaque, *VkMemoryHostPointerPropertiesEXT) callconv(VK_CC) VkResult;
const PFN_vkCreateShaderModule = *const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*const anyopaque, *VkShaderModule) callconv(VK_CC) VkResult;
const PFN_vkDestroyShaderModule = *const fn (VkDevice, VkShaderModule, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkCreatePipelineLayout = *const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*const anyopaque, *VkPipelineLayout) callconv(VK_CC) VkResult;
const PFN_vkDestroyPipelineLayout = *const fn (VkDevice, VkPipelineLayout, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkCreateComputePipelines = *const fn (VkDevice, VkPipelineCache, u32, [*]const VkComputePipelineCreateInfo, ?*const anyopaque, [*]VkPipeline) callconv(VK_CC) VkResult;
const PFN_vkDestroyPipeline = *const fn (VkDevice, VkPipeline, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkResetCommandBuffer = *const fn (VkCommandBuffer, VkFlags) callconv(VK_CC) VkResult;
const PFN_vkBeginCommandBuffer = *const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(VK_CC) VkResult;
const PFN_vkEndCommandBuffer = *const fn (VkCommandBuffer) callconv(VK_CC) VkResult;
const PFN_vkCmdBindPipeline = *const fn (VkCommandBuffer, u32, VkPipeline) callconv(VK_CC) void;
const PFN_vkCmdPushConstants = *const fn (VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const anyopaque) callconv(VK_CC) void;
const PFN_vkCmdDispatch = *const fn (VkCommandBuffer, u32, u32, u32) callconv(VK_CC) void;
const PFN_vkCmdPipelineBarrier = *const fn (VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, ?[*]const VkMemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(VK_CC) void;
const PFN_vkQueueSubmit = *const fn (VkQueue, u32, [*]const VkSubmitInfo, VkFence) callconv(VK_CC) VkResult;

/// Push constants for `emitFlashAttnPrefill` WMMA (`kv_mode` 0/1, 72 bytes) & legacy `flash_attn_prefill.comp`.
pub const FlashAttnPushConstants = extern struct {
    q_addr: u64,
    g_addr: u64,
    kk_addr: u64,
    kv_addr: u64,
    mo_addr: u64,
    kk_sc_addr: u64 = 0,
    kv_sc_addr: u64 = 0,
    n: u32,
    pos0: u32,
    invs: f32,
    kv_mode: u32 = 0,
};

comptime {
    if (@sizeOf(FlashAttnPushConstants) != 72) @compileError("FlashAttnPushConstants must be 72 bytes");
    if (@offsetOf(FlashAttnPushConstants, "q_addr") != 0) @compileError("q_addr offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "g_addr") != 8) @compileError("g_addr offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "kk_addr") != 16) @compileError("kk_addr offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "kv_addr") != 24) @compileError("kv_addr offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "mo_addr") != 32) @compileError("mo_addr offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "kk_sc_addr") != 40) @compileError("kk_sc_addr offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "kv_sc_addr") != 48) @compileError("kv_sc_addr offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "n") != 56) @compileError("n offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "pos0") != 60) @compileError("pos0 offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "invs") != 64) @compileError("invs offset mismatch");
    if (@offsetOf(FlashAttnPushConstants, "kv_mode") != 68) @compileError("kv_mode offset mismatch");
}

pub const VkBufferObj = struct {
    handle: VkBuffer = VK_NULL_HANDLE,
    memory: VkDeviceMemory = VK_NULL_HANDLE,
    gpu_addr: VkDeviceAddress = 0, // exact GPU address of the requested slice start
    ptr: ?[*]u8 = null,
    len: usize = 0,
    imported: bool = false,
};

pub const VkContext = struct {
    dll: ?*anyopaque = null,
    instance: VkInstance = null,
    phys: VkPhysicalDevice = null,
    device: VkDevice = null,
    queue: VkQueue = null,
    queue_family: u32 = 0,
    cmd_pool: VkCommandPool = null,
    cmd: VkCommandBuffer = null,
    fence: VkFence = VK_NULL_HANDLE,
    pipe_layout: VkPipelineLayout = VK_NULL_HANDLE,
    pipe_iron4: VkPipeline = VK_NULL_HANDLE,
    pipe_q8pl: VkPipeline = VK_NULL_HANDLE,
    pipe_wmma_q4p: VkPipeline = VK_NULL_HANDLE,
    pipe_n16_iron4: VkPipeline = VK_NULL_HANDLE,
    pipe_n16_q8pl: VkPipeline = VK_NULL_HANDLE,
    pipe_n16_q4p: VkPipeline = VK_NULL_HANDLE,
    pipe_gemv_q4p: VkPipeline = VK_NULL_HANDLE,
    pipe_gemv_q8p: VkPipeline = VK_NULL_HANDLE,
    gemv_enabled: bool = true,
    pipe_moe_gu: VkPipeline = VK_NULL_HANDLE,
    pipe_moe_dn: VkPipeline = VK_NULL_HANDLE,
    pipe_swiglu: VkPipeline = VK_NULL_HANDLE,
    pipe_snake: VkPipeline = VK_NULL_HANDLE,
    pipe_im2col3x3: VkPipeline = VK_NULL_HANDLE,
    pipe_tconv_im2col: VkPipeline = VK_NULL_HANDLE,
    pipe_reduce: VkPipeline = VK_NULL_HANDLE,
    pipe_hc_silu: VkPipeline = VK_NULL_HANDLE,
    pipe_hc_outmix: VkPipeline = VK_NULL_HANDLE,
    pipe_flash_attn: VkPipeline = VK_NULL_HANDLE,
    pipe_flash_attn_q8: VkPipeline = VK_NULL_HANDLE,
    supports_wmma: bool = false,

    mem_props: VkPhysicalDeviceMemoryProperties = .{},
    device_name: [256]u8 = @splat(0),
    has_ext_host: bool = false,
    min_host_align: usize = 4096,
    recording: bool = false,
    submitted: bool = false,

    // Function pointers
    vkDestroyInstance: ?PFN_vkDestroyInstance = null,
    vkDestroyDevice: ?PFN_vkDestroyDevice = null,
    vkDestroyCommandPool: PFN_vkDestroyCommandPool = undefined,
    vkDestroyFence: PFN_vkDestroyFence = undefined,
    vkWaitForFences: PFN_vkWaitForFences = undefined,
    vkResetFences: PFN_vkResetFences = undefined,
    vkCreateBuffer: PFN_vkCreateBuffer = undefined,
    vkDestroyBuffer: PFN_vkDestroyBuffer = undefined,
    vkGetBufferMemoryRequirements: PFN_vkGetBufferMemoryRequirements = undefined,
    vkAllocateMemory: PFN_vkAllocateMemory = undefined,
    vkFreeMemory: PFN_vkFreeMemory = undefined,
    vkBindBufferMemory: PFN_vkBindBufferMemory = undefined,
    vkMapMemory: PFN_vkMapMemory = undefined,
    vkUnmapMemory: PFN_vkUnmapMemory = undefined,
    vkGetBufferDeviceAddress: PFN_vkGetBufferDeviceAddress = undefined,
    vkGetMemoryHostPointerPropertiesEXT: ?PFN_vkGetMemoryHostPointerPropertiesEXT = null,
    vkCreateShaderModule: PFN_vkCreateShaderModule = undefined,
    vkDestroyShaderModule: PFN_vkDestroyShaderModule = undefined,
    vkCreatePipelineLayout: PFN_vkCreatePipelineLayout = undefined,
    vkDestroyPipelineLayout: PFN_vkDestroyPipelineLayout = undefined,
    vkCreateComputePipelines: PFN_vkCreateComputePipelines = undefined,
    vkDestroyPipeline: PFN_vkDestroyPipeline = undefined,
    vkResetCommandBuffer: PFN_vkResetCommandBuffer = undefined,
    vkBeginCommandBuffer: PFN_vkBeginCommandBuffer = undefined,
    vkEndCommandBuffer: PFN_vkEndCommandBuffer = undefined,
    vkCmdBindPipeline: PFN_vkCmdBindPipeline = undefined,
    vkCmdPushConstants: PFN_vkCmdPushConstants = undefined,
    vkCmdDispatch: PFN_vkCmdDispatch = undefined,
    vkCmdPipelineBarrier: PFN_vkCmdPipelineBarrier = undefined,
    vkQueueSubmit: PFN_vkQueueSubmit = undefined,

    pub fn init(allocator: std.mem.Allocator) !VkContext {
        if (comptime !is_supported) return error.UnsupportedPlatform;

        var self = VkContext{};
        const dll = if (comptime is_windows)
            (hrx.win.LoadLibraryA("vulkan-1.dll") orelse return error.VulkanDllNotFound)
        else
            (hrx.win.LoadLibraryA("libvulkan.so.1") orelse hrx.win.LoadLibraryA("libvulkan.so") orelse return error.VulkanDllNotFound);
        self.dll = dll;
        errdefer self.deinit();

        const gipa_raw = hrx.win.GetProcAddress(dll, "vkGetInstanceProcAddr") orelse return error.VulkanMissingSymbol;
        const vkGetInstanceProcAddr: PFN_vkGetInstanceProcAddr = @ptrCast(@alignCast(gipa_raw));

        const loadInst = struct {
            fn f(comptime T: type, gipa: PFN_vkGetInstanceProcAddr, inst: VkInstance, name: [*:0]const u8) !T {
                const p = gipa(inst, name) orelse return error.VulkanMissingSymbol;
                return @ptrCast(@alignCast(p));
            }
        }.f;

        const vkCreateInstance = try loadInst(PFN_vkCreateInstance, vkGetInstanceProcAddr, null, "vkCreateInstance");
        const app_info = VkApplicationInfo{
            .pApplicationName = "trihelix",
            .pEngineName = "trihelix",
        };
        const inst_ci = VkInstanceCreateInfo{ .pApplicationInfo = &app_info };
        if (vkCreateInstance(&inst_ci, null, &self.instance) != VK_SUCCESS) return error.VulkanCreateInstanceFailed;

        self.vkDestroyInstance = try loadInst(PFN_vkDestroyInstance, vkGetInstanceProcAddr, self.instance, "vkDestroyInstance");
        const vkEnumeratePhysicalDevices = try loadInst(PFN_vkEnumeratePhysicalDevices, vkGetInstanceProcAddr, self.instance, "vkEnumeratePhysicalDevices");
        const vkGetPhysicalDeviceProperties2 = try loadInst(PFN_vkGetPhysicalDeviceProperties2, vkGetInstanceProcAddr, self.instance, "vkGetPhysicalDeviceProperties2");
        const vkGetPhysicalDeviceMemoryProperties = try loadInst(PFN_vkGetPhysicalDeviceMemoryProperties, vkGetInstanceProcAddr, self.instance, "vkGetPhysicalDeviceMemoryProperties");
        const vkGetPhysicalDeviceQueueFamilyProperties = try loadInst(PFN_vkGetPhysicalDeviceQueueFamilyProperties, vkGetInstanceProcAddr, self.instance, "vkGetPhysicalDeviceQueueFamilyProperties");
        const vkEnumerateDeviceExtensionProperties = try loadInst(PFN_vkEnumerateDeviceExtensionProperties, vkGetInstanceProcAddr, self.instance, "vkEnumerateDeviceExtensionProperties");
        const vkCreateDevice = try loadInst(PFN_vkCreateDevice, vkGetInstanceProcAddr, self.instance, "vkCreateDevice");
        const vkGetDeviceProcAddr = try loadInst(PFN_vkGetDeviceProcAddr, vkGetInstanceProcAddr, self.instance, "vkGetDeviceProcAddr");

        var dev_cnt: u32 = 0;
        if (vkEnumeratePhysicalDevices(self.instance, &dev_cnt, null) != VK_SUCCESS or dev_cnt == 0) return error.VulkanNoDevice;
        var devs: [8]VkPhysicalDevice = @splat(null);
        var n_devs: u32 = @min(dev_cnt, 8);
        if (vkEnumeratePhysicalDevices(self.instance, &n_devs, &devs) != VK_SUCCESS) return error.VulkanNoDevice;

        // Pick first device supporting VK_KHR_cooperative_matrix (prefer AMD Radeon)
        var chosen: VkPhysicalDevice = null;
        var chosen_ext_host: bool = false;
        var chosen_align: usize = 4096;
        for (devs[0..n_devs]) |pd| {
            var ext_cnt: u32 = 0;
            _ = vkEnumerateDeviceExtensionProperties(pd, null, &ext_cnt, null);
            const exts = try allocator.alloc(VkExtensionProperties, ext_cnt);
            defer allocator.free(exts);
            _ = vkEnumerateDeviceExtensionProperties(pd, null, &ext_cnt, exts.ptr);

            var has_cm = false;
            var has_eh = false;
            for (exts) |*e| {
                const name = std.mem.sliceTo(&e.extensionName, 0);
                if (std.mem.eql(u8, name, "VK_KHR_cooperative_matrix")) has_cm = true;
                if (std.mem.eql(u8, name, "VK_EXT_external_memory_host")) has_eh = true;
            }
            if (!has_cm) continue;

            var eh_props = VkPhysicalDeviceExternalMemoryHostPropertiesEXT{};
            var props2 = VkPhysicalDeviceProperties2{ .pNext = if (has_eh) @ptrCast(&eh_props) else null };
            vkGetPhysicalDeviceProperties2(pd, &props2);

            chosen = pd;
            chosen_ext_host = has_eh;
            chosen_align = @intCast(eh_props.minImportedHostPointerAlignment);
            self.device_name = props2.properties.deviceName;
            if (props2.properties.vendorID == 0x1002) break; // Prefer AMD Radeon
        }
        if (chosen == null) return error.VulkanNoCoopMatrixDevice;
        self.phys = chosen;
        self.has_ext_host = chosen_ext_host;
        self.min_host_align = @max(chosen_align, 4096);
        vkGetPhysicalDeviceMemoryProperties(self.phys, &self.mem_props);

        // Find compute queue family
        var qf_cnt: u32 = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(self.phys, &qf_cnt, null);
        var qfs: [16]VkQueueFamilyProperties = @splat(.{});
        var n_qf: u32 = @min(qf_cnt, 16);
        vkGetPhysicalDeviceQueueFamilyProperties(self.phys, &n_qf, &qfs);
        var found_qf: ?u32 = null;
        for (qfs[0..n_qf], 0..) |q, qi| {
            if ((q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                found_qf = @intCast(qi);
                // Prefer pure compute queue if available? Actually queue 0 (graphics+compute) is safest on AMD Windows!
                break;
            }
        }
        self.queue_family = found_qf orelse return error.VulkanNoComputeQueue;

        // Enable Vulkan 1.1/1.2/1.3 + CooperativeMatrix features
        var cm_feat = VkPhysicalDeviceCooperativeMatrixFeaturesKHR{ .cooperativeMatrix = 1 };
        var v13_feat = VkPhysicalDeviceVulkan13Features{ .pNext = &cm_feat };
        var v12_feat = VkPhysicalDeviceVulkan12Features{ .pNext = &v13_feat };
        var v11_feat = VkPhysicalDeviceVulkan11Features{ .pNext = &v12_feat };
        var feat2 = VkPhysicalDeviceFeatures2{ .pNext = &v11_feat };
        feat2.features.raw[40] = 1; // shaderInt64 (index 40 in VkPhysicalDeviceFeatures)
        feat2.features.raw[41] = 1; // shaderInt16 (index 41 in VkPhysicalDeviceFeatures)

        var ext_names: [2][*:0]const u8 = undefined;
        var n_ext: u32 = 0;
        ext_names[n_ext] = "VK_KHR_cooperative_matrix";
        n_ext += 1;
        if (self.has_ext_host) {
            ext_names[n_ext] = "VK_EXT_external_memory_host";
            n_ext += 1;
        }

        const prio: [1]f32 = .{1.0};
        const qci = [1]VkDeviceQueueCreateInfo{.{
            .queueFamilyIndex = self.queue_family,
            .queueCount = 1,
            .pQueuePriorities = &prio,
        }};
        const dci = VkDeviceCreateInfo{
            .pNext = &feat2,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &qci,
            .enabledExtensionCount = n_ext,
            .ppEnabledExtensionNames = &ext_names,
        };
        if (vkCreateDevice(self.phys, &dci, null, &self.device) != VK_SUCCESS) return error.VulkanCreateDeviceFailed;

        const loadDev = struct {
            fn f(comptime T: type, gdpa: PFN_vkGetDeviceProcAddr, dev: VkDevice, name: [*:0]const u8) !T {
                const p = gdpa(dev, name) orelse return error.VulkanMissingSymbol;
                return @ptrCast(@alignCast(p));
            }
        }.f;

        self.vkDestroyDevice = try loadDev(PFN_vkDestroyDevice, vkGetDeviceProcAddr, self.device, "vkDestroyDevice");
        const vkGetDeviceQueue = try loadDev(PFN_vkGetDeviceQueue, vkGetDeviceProcAddr, self.device, "vkGetDeviceQueue");
        const vkCreateCommandPool = try loadDev(PFN_vkCreateCommandPool, vkGetDeviceProcAddr, self.device, "vkCreateCommandPool");
        self.vkDestroyCommandPool = try loadDev(PFN_vkDestroyCommandPool, vkGetDeviceProcAddr, self.device, "vkDestroyCommandPool");
        const vkAllocateCommandBuffers = try loadDev(PFN_vkAllocateCommandBuffers, vkGetDeviceProcAddr, self.device, "vkAllocateCommandBuffers");
        const vkCreateFence = try loadDev(PFN_vkCreateFence, vkGetDeviceProcAddr, self.device, "vkCreateFence");
        self.vkDestroyFence = try loadDev(PFN_vkDestroyFence, vkGetDeviceProcAddr, self.device, "vkDestroyFence");
        self.vkWaitForFences = try loadDev(PFN_vkWaitForFences, vkGetDeviceProcAddr, self.device, "vkWaitForFences");
        self.vkResetFences = try loadDev(PFN_vkResetFences, vkGetDeviceProcAddr, self.device, "vkResetFences");
        self.vkCreateBuffer = try loadDev(PFN_vkCreateBuffer, vkGetDeviceProcAddr, self.device, "vkCreateBuffer");
        self.vkDestroyBuffer = try loadDev(PFN_vkDestroyBuffer, vkGetDeviceProcAddr, self.device, "vkDestroyBuffer");
        self.vkGetBufferMemoryRequirements = try loadDev(PFN_vkGetBufferMemoryRequirements, vkGetDeviceProcAddr, self.device, "vkGetBufferMemoryRequirements");
        self.vkAllocateMemory = try loadDev(PFN_vkAllocateMemory, vkGetDeviceProcAddr, self.device, "vkAllocateMemory");
        self.vkFreeMemory = try loadDev(PFN_vkFreeMemory, vkGetDeviceProcAddr, self.device, "vkFreeMemory");
        self.vkBindBufferMemory = try loadDev(PFN_vkBindBufferMemory, vkGetDeviceProcAddr, self.device, "vkBindBufferMemory");
        self.vkMapMemory = try loadDev(PFN_vkMapMemory, vkGetDeviceProcAddr, self.device, "vkMapMemory");
        self.vkUnmapMemory = try loadDev(PFN_vkUnmapMemory, vkGetDeviceProcAddr, self.device, "vkUnmapMemory");
        self.vkGetBufferDeviceAddress = try loadDev(PFN_vkGetBufferDeviceAddress, vkGetDeviceProcAddr, self.device, "vkGetBufferDeviceAddress");
        if (self.has_ext_host) {
            if (vkGetDeviceProcAddr(self.device, "vkGetMemoryHostPointerPropertiesEXT")) |p| {
                self.vkGetMemoryHostPointerPropertiesEXT = @ptrCast(@alignCast(p));
            }
        }
        self.vkCreateShaderModule = try loadDev(PFN_vkCreateShaderModule, vkGetDeviceProcAddr, self.device, "vkCreateShaderModule");
        self.vkDestroyShaderModule = try loadDev(PFN_vkDestroyShaderModule, vkGetDeviceProcAddr, self.device, "vkDestroyShaderModule");
        self.vkCreatePipelineLayout = try loadDev(PFN_vkCreatePipelineLayout, vkGetDeviceProcAddr, self.device, "vkCreatePipelineLayout");
        self.vkDestroyPipelineLayout = try loadDev(PFN_vkDestroyPipelineLayout, vkGetDeviceProcAddr, self.device, "vkDestroyPipelineLayout");
        self.vkCreateComputePipelines = try loadDev(PFN_vkCreateComputePipelines, vkGetDeviceProcAddr, self.device, "vkCreateComputePipelines");
        self.vkDestroyPipeline = try loadDev(PFN_vkDestroyPipeline, vkGetDeviceProcAddr, self.device, "vkDestroyPipeline");
        self.vkResetCommandBuffer = try loadDev(PFN_vkResetCommandBuffer, vkGetDeviceProcAddr, self.device, "vkResetCommandBuffer");
        self.vkBeginCommandBuffer = try loadDev(PFN_vkBeginCommandBuffer, vkGetDeviceProcAddr, self.device, "vkBeginCommandBuffer");
        self.vkEndCommandBuffer = try loadDev(PFN_vkEndCommandBuffer, vkGetDeviceProcAddr, self.device, "vkEndCommandBuffer");
        self.vkCmdBindPipeline = try loadDev(PFN_vkCmdBindPipeline, vkGetDeviceProcAddr, self.device, "vkCmdBindPipeline");
        self.vkCmdPushConstants = try loadDev(PFN_vkCmdPushConstants, vkGetDeviceProcAddr, self.device, "vkCmdPushConstants");
        self.vkCmdDispatch = try loadDev(PFN_vkCmdDispatch, vkGetDeviceProcAddr, self.device, "vkCmdDispatch");
        self.vkCmdPipelineBarrier = try loadDev(PFN_vkCmdPipelineBarrier, vkGetDeviceProcAddr, self.device, "vkCmdPipelineBarrier");
        self.vkQueueSubmit = try loadDev(PFN_vkQueueSubmit, vkGetDeviceProcAddr, self.device, "vkQueueSubmit");

        vkGetDeviceQueue(self.device, self.queue_family, 0, &self.queue);

        const cpci = VkCommandPoolCreateInfo{ .queueFamilyIndex = self.queue_family };
        if (vkCreateCommandPool(self.device, &cpci, null, &self.cmd_pool) != VK_SUCCESS) return error.VulkanCreatePoolFailed;

        var cbs: [1]VkCommandBuffer = .{null};
        const cbai = VkCommandBufferAllocateInfo{ .commandPool = self.cmd_pool, .commandBufferCount = 1 };
        if (vkAllocateCommandBuffers(self.device, &cbai, &cbs) != VK_SUCCESS) return error.VulkanAllocCmdFailed;
        self.cmd = cbs[0];

        const fci = VkFenceCreateInfo{};
        if (vkCreateFence(self.device, &fci, null, &self.fence) != VK_SUCCESS) return error.VulkanCreateFenceFailed;

        // Shared push-constant pipeline layout (80 bytes covers all kernels including 72B FlashAttn, zero descriptor sets!)
        const pcr = [1]VkPushConstantRange{.{
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = 80,
        }};
        const plci = VkPipelineLayoutCreateInfo{
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &pcr,
        };
        if (self.vkCreatePipelineLayout(self.device, &plci, null, &self.pipe_layout) != VK_SUCCESS) return error.VulkanPipelineLayoutFailed;

        // Compile all Wave32 WMMA + elementwise pipelines
        {
            const spv = try vk_spv.emitWmmaGemm(allocator, .iron_int4);
            defer allocator.free(spv);
            self.pipe_iron4 = try self.createComputePipeline(spv, true);
        }
        {
            const spv = try vk_spv.emitWmmaGemm(allocator, .q8_planar);
            defer allocator.free(spv);
            self.pipe_q8pl = try self.createComputePipeline(spv, true);
        }
        {
            const spv = try vk_spv.emitWmmaGemm(allocator, .q4_planar);
            defer allocator.free(spv);
            self.pipe_wmma_q4p = try self.createComputePipeline(spv, true);
        }
        {
            const spv = try vk_spv.emitWmmaGemmN16(allocator, .iron_int4);
            defer allocator.free(spv);
            self.pipe_n16_iron4 = try self.createComputePipeline(spv, true);
        }
        {
            const spv = try vk_spv.emitWmmaGemmN16(allocator, .q8_planar);
            defer allocator.free(spv);
            self.pipe_n16_q8pl = try self.createComputePipeline(spv, true);
        }
        {
            const spv = try vk_spv.emitWmmaGemmN16(allocator, .q4_planar);
            defer allocator.free(spv);
            self.pipe_n16_q4p = try self.createComputePipeline(spv, true);
        }
        if (!envFlagOn("TRIHELIX_NO_VK_GEMV")) {
            const spv4 = try vk_spv.emitGemvPlanar(allocator, .q4_planar);
            defer allocator.free(spv4);
            self.pipe_gemv_q4p = try self.createComputePipeline(spv4, true);
            const spv8 = try vk_spv.emitGemvPlanar(allocator, .q8_planar);
            defer allocator.free(spv8);
            self.pipe_gemv_q8p = try self.createComputePipeline(spv8, true);
        } else {
            self.gemv_enabled = false;
        }
        {
            const spv = try vk_spv.emitMoeWmma(allocator, false);
            defer allocator.free(spv);
            self.pipe_moe_gu = try self.createComputePipeline(spv, true);
        }
        {
            const spv = try vk_spv.emitMoeWmma(allocator, true);
            defer allocator.free(spv);
            self.pipe_moe_dn = try self.createComputePipeline(spv, true);
        }
        {
            const spv = try vk_spv.emitMoeSwigluF16(allocator);
            defer allocator.free(spv);
            self.pipe_swiglu = try self.createComputePipeline(spv, false);
        }
        {
            const spv = try vk_spv.emitSnakeBetaF32(allocator);
            defer allocator.free(spv);
            self.pipe_snake = try self.createComputePipeline(spv, false);
        }
        {
            const spv = try vk_spv.emitIm2Col3x3F16(allocator);
            defer allocator.free(spv);
            self.pipe_im2col3x3 = try self.createComputePipeline(spv, false);
        }
        {
            const spv = try vk_spv.emitTconvIm2ColF16(allocator);
            defer allocator.free(spv);
            self.pipe_tconv_im2col = try self.createComputePipeline(spv, false);
        }
        {
            const spv = try vk_spv.emitMoeReduceAdd(allocator);
            defer allocator.free(spv);
            self.pipe_reduce = try self.createComputePipeline(spv, false);
        }
        {
            const spv = try vk_spv.emitHcSiluF16(allocator);
            defer allocator.free(spv);
            self.pipe_hc_silu = try self.createComputePipeline(spv, false);
        }
        {
            const spv = try vk_spv.emitHcOutMix(allocator);
            defer allocator.free(spv);
            self.pipe_hc_outmix = try self.createComputePipeline(spv, false);
        }
        {
            // Pure-Zig SPIR-V 1.6 WMMA causal flash-attention (Wave32 mandatory on RDNA 3.5); fallback to .spv if unavailable.
            const spv0 = try vk_spv.emitFlashAttnPrefill(allocator, 0);
            defer allocator.free(spv0);
            if (self.createComputePipeline(spv0, true)) |p0| {
                self.pipe_flash_attn = p0;
                self.supports_wmma = true;
                const spv1 = try vk_spv.emitFlashAttnPrefill(allocator, 1);
                defer allocator.free(spv1);
                self.pipe_flash_attn_q8 = self.createComputePipeline(spv1, true) catch VK_NULL_HANDLE;
            } else |_| {
                const bytes = @embedFile("shaders/flash_attn_prefill.spv");
                const words = try allocator.alloc(u32, bytes.len / 4);
                defer allocator.free(words);
                @memcpy(std.mem.sliceAsBytes(words), bytes);
                self.pipe_flash_attn = self.createComputePipeline(words, false) catch VK_NULL_HANDLE;
                self.supports_wmma = false;
            }
        }

        return self;
    }

    fn createComputePipeline(self: *VkContext, spv: []const u32, wave32: bool) !VkPipeline {
        const smci = VkShaderModuleCreateInfo{
            .codeSize = spv.len * 4,
            .pCode = spv.ptr,
        };
        var sm: VkShaderModule = VK_NULL_HANDLE;
        if (self.vkCreateShaderModule(self.device, &smci, null, &sm) != VK_SUCCESS) return error.VulkanShaderModuleFailed;
        defer self.vkDestroyShaderModule(self.device, sm, null);

        const sub_ci = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{ .requiredSubgroupSize = 32 };
        const cpci = [1]VkComputePipelineCreateInfo{.{
            .stage = .{
                .pNext = if (wave32) &sub_ci else null,
                .flags = if (wave32) VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT else 0,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm,
                .pName = "main",
            },
            .layout = self.pipe_layout,
        }};
        var pipe: [1]VkPipeline = .{VK_NULL_HANDLE};
        if (self.vkCreateComputePipelines(self.device, VK_NULL_HANDLE, 1, &cpci, null, &pipe) != VK_SUCCESS) return error.VulkanPipelineCreateFailed;
        return pipe[0];
    }

    pub fn deinit(self: *VkContext) void {
        if (self.device != null) {
            if (self.submitted) self.waitIdle() catch {};
            if (self.pipe_iron4 != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_iron4, null);
            if (self.pipe_q8pl != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_q8pl, null);
            if (self.pipe_wmma_q4p != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_wmma_q4p, null);
            if (self.pipe_n16_iron4 != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_n16_iron4, null);
            if (self.pipe_n16_q8pl != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_n16_q8pl, null);
            if (self.pipe_n16_q4p != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_n16_q4p, null);
            if (self.pipe_gemv_q4p != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_gemv_q4p, null);
            if (self.pipe_gemv_q8p != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_gemv_q8p, null);
            if (self.pipe_moe_gu != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_moe_gu, null);
            if (self.pipe_moe_dn != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_moe_dn, null);
            if (self.pipe_swiglu != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_swiglu, null);
            if (self.pipe_snake != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_snake, null);
            if (self.pipe_im2col3x3 != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_im2col3x3, null);
            if (self.pipe_tconv_im2col != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_tconv_im2col, null);
            if (self.pipe_reduce != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_reduce, null);
            if (self.pipe_hc_silu != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_hc_silu, null);
            if (self.pipe_hc_outmix != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_hc_outmix, null);
            if (self.pipe_flash_attn != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_flash_attn, null);
            if (self.pipe_flash_attn_q8 != VK_NULL_HANDLE) self.vkDestroyPipeline(self.device, self.pipe_flash_attn_q8, null);
            if (self.pipe_layout != VK_NULL_HANDLE) self.vkDestroyPipelineLayout(self.device, self.pipe_layout, null);
            if (self.fence != VK_NULL_HANDLE) self.vkDestroyFence(self.device, self.fence, null);
            if (self.cmd_pool != null) self.vkDestroyCommandPool(self.device, self.cmd_pool, null);
            if (self.vkDestroyDevice) |destroy_dev| destroy_dev(self.device, null);
            self.device = null;
        }
        if (self.instance != null) {
            if (self.vkDestroyInstance) |destroy_inst| destroy_inst(self.instance, null);
            self.instance = null;
        }
        if (comptime is_supported) {
            if (self.dll) |d| {
                _ = hrx.win.FreeLibrary(d);
                self.dll = null;
            }
        }
    }

    pub fn deviceName(self: *const VkContext) []const u8 {
        return std.mem.sliceTo(&self.device_name, 0);
    }

    fn findMemType(self: *const VkContext, type_bits: u32, req: VkFlags, pref: VkFlags) ?u32 {
        // First pass: match required + preferred
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) == 0) continue;
            const fl = self.mem_props.memoryTypes[i].propertyFlags;
            if ((fl & (req | pref)) == (req | pref)) return @intCast(i);
        }
        // Second pass: match required only
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) == 0) continue;
            const fl = self.mem_props.memoryTypes[i].propertyFlags;
            if ((fl & req) == req) return @intCast(i);
        }
        return null;
    }

    /// Allocate a persistent mapped HOST_VISIBLE | HOST_COHERENT buffer (preferring DEVICE_LOCAL ReBAR/APU).
    pub fn allocHostBuffer(self: *VkContext, byte_len: usize, prefer_cached: bool) !VkBufferObj {
        const size_aligned = std.mem.alignForward(usize, @max(byte_len, 256), 256);
        const bci = VkBufferCreateInfo{
            .size = size_aligned,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        };
        var buf: VkBuffer = VK_NULL_HANDLE;
        if (self.vkCreateBuffer(self.device, &bci, null, &buf) != VK_SUCCESS) return error.VulkanCreateBufferFailed;
        errdefer self.vkDestroyBuffer(self.device, buf, null);

        var req = VkMemoryRequirements{};
        self.vkGetBufferMemoryRequirements(self.device, buf, &req);

        const pref: VkFlags = if (prefer_cached) VK_MEMORY_PROPERTY_HOST_CACHED_BIT else VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const mt = self.findMemType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, pref) orelse
            return error.VulkanNoMemoryType;

        const fl_info = VkMemoryAllocateFlagsInfo{ .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
        const mai = VkMemoryAllocateInfo{
            .pNext = &fl_info,
            .allocationSize = req.size,
            .memoryTypeIndex = mt,
        };
        var mem: VkDeviceMemory = VK_NULL_HANDLE;
        if (self.vkAllocateMemory(self.device, &mai, null, &mem) != VK_SUCCESS) return error.VulkanAllocMemoryFailed;
        errdefer self.vkFreeMemory(self.device, mem, null);

        if (self.vkBindBufferMemory(self.device, buf, mem, 0) != VK_SUCCESS) return error.VulkanBindMemoryFailed;

        var mapped: ?*anyopaque = null;
        if (self.vkMapMemory(self.device, mem, 0, size_aligned, 0, &mapped) != VK_SUCCESS or mapped == null) return error.VulkanMapMemoryFailed;

        const bdai = VkBufferDeviceAddressInfo{ .buffer = buf };
        const addr = self.vkGetBufferDeviceAddress(self.device, &bdai);
        if (addr == 0) return error.VulkanGetAddrFailed;

        return .{
            .handle = buf,
            .memory = mem,
            .gpu_addr = addr,
            .ptr = @ptrCast(mapped.?),
            .len = byte_len,
            .imported = false,
        };
    }

    /// Zero-copy import an existing host memory range (`VirtualAlloc`, `MapViewOfFile`, or HRX BO) into Vulkan!
    /// Aligns the imported range down/up to `min_host_align` and returns `gpu_addr` pointing to exact `host_ptr`.
    pub fn tryImportHostMemory(self: *VkContext, host_ptr: [*]const u8, byte_len: usize) ?VkBufferObj {
        const get_props = self.vkGetMemoryHostPointerPropertiesEXT orelse return null;
        const align_b = self.min_host_align;
        const raw_addr = @intFromPtr(host_ptr);
        const aligned_addr = raw_addr & ~(align_b - 1);
        const delta = raw_addr - aligned_addr;
        const aligned_len = std.mem.alignForward(usize, delta + byte_len, align_b);
        const aligned_ptr: *const anyopaque = @ptrFromInt(aligned_addr);

        const handle_types = [_]VkFlags{
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT,
        };

        for (handle_types) |ht| {
            var hp = VkMemoryHostPointerPropertiesEXT{};
            if (get_props(self.device, ht, aligned_ptr, &hp) != VK_SUCCESS or hp.memoryTypeBits == 0) continue;

            const emb = VkExternalMemoryBufferCreateInfo{ .handleTypes = ht };
            const bci = VkBufferCreateInfo{
                .pNext = &emb,
                .size = aligned_len,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            var buf: VkBuffer = VK_NULL_HANDLE;
            if (self.vkCreateBuffer(self.device, &bci, null, &buf) != VK_SUCCESS) continue;

            var req = VkMemoryRequirements{};
            self.vkGetBufferMemoryRequirements(self.device, buf, &req);
            const valid_bits = req.memoryTypeBits & hp.memoryTypeBits;
            if (req.size > aligned_len or valid_bits == 0) {
                self.vkDestroyBuffer(self.device, buf, null);
                continue;
            }

            const mt = self.findMemType(valid_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) orelse
                self.findMemType(valid_bits, 0, 0) orelse {
                self.vkDestroyBuffer(self.device, buf, null);
                continue;
            };

            const imp = VkImportMemoryHostPointerInfoEXT{ .handleType = ht, .pHostPointer = @constCast(aligned_ptr) };
            const fl_info = VkMemoryAllocateFlagsInfo{ .pNext = &imp, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
            const mai = VkMemoryAllocateInfo{ .pNext = &fl_info, .allocationSize = aligned_len, .memoryTypeIndex = mt };
            var mem: VkDeviceMemory = VK_NULL_HANDLE;
            if (self.vkAllocateMemory(self.device, &mai, null, &mem) != VK_SUCCESS) {
                self.vkDestroyBuffer(self.device, buf, null);
                continue;
            }
            if (self.vkBindBufferMemory(self.device, buf, mem, 0) != VK_SUCCESS) {
                self.vkFreeMemory(self.device, mem, null);
                self.vkDestroyBuffer(self.device, buf, null);
                continue;
            }
            const bdai = VkBufferDeviceAddressInfo{ .buffer = buf };
            const base_gpu = self.vkGetBufferDeviceAddress(self.device, &bdai);
            if (base_gpu == 0) {
                self.vkFreeMemory(self.device, mem, null);
                self.vkDestroyBuffer(self.device, buf, null);
                continue;
            }
            return .{
                .handle = buf,
                .memory = mem,
                .gpu_addr = base_gpu + delta,
                .ptr = @constCast(host_ptr),
                .len = byte_len,
                .imported = true,
            };
        }
        return null;
    }

    pub fn freeBuffer(self: *VkContext, b: *VkBufferObj) void {
        if (b.handle == VK_NULL_HANDLE) return;
        if (!b.imported and b.ptr != null) self.vkUnmapMemory(self.device, b.memory);
        self.vkDestroyBuffer(self.device, b.handle, null);
        self.vkFreeMemory(self.device, b.memory, null);
        b.* = .{};
    }

    pub fn begin(self: *VkContext) !void {
        if (self.submitted) try self.waitIdle();
        if (self.recording) return;
        if (self.vkResetCommandBuffer(self.cmd, 0) != VK_SUCCESS) return error.VulkanResetCmdFailed;
        const cbbi = VkCommandBufferBeginInfo{};
        if (self.vkBeginCommandBuffer(self.cmd, &cbbi) != VK_SUCCESS) return error.VulkanBeginCmdFailed;
        self.recording = true;
    }

    pub fn recordBarrier(self: *VkContext) void {
        const mb = [1]VkMemoryBarrier{.{}};
        self.vkCmdPipelineBarrier(self.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, null, 0, null);
    }

    pub fn recordWmmaGemm(
        self: *VkContext,
        kind: vk_spv.WeightKind,
        pc: vk_spv.WmmaPushConstants,
    ) void {
        // N = 1 (single-token decode): the 16-column WMMA tile would waste 15/16 of its work, so use the Wave32 GEMV.
        if (pc.N == 1 and self.gemv_enabled and kind != .iron_int4 and pc.K <= 4096) {
            const gp = if (kind == .q4_planar) self.pipe_gemv_q4p else self.pipe_gemv_q8p;
            self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gp);
            self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.WmmaPushConstants), &pc);
            self.vkCmdDispatch(self.cmd, (pc.M + 3) / 4, 1, 1);
            return;
        }
        // N <= 16 (speculative decode / small MoE): narrow BM=64 x BN=16 WMMA avoids 75-94% tile waste & cuts VGPRs 4x.
        if (pc.N <= 16) {
            const pipe16 = switch (kind) {
                .iron_int4 => self.pipe_n16_iron4,
                .q8_planar => self.pipe_n16_q8pl,
                .q4_planar => self.pipe_n16_q4p,
            };
            self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe16);
            self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.WmmaPushConstants), &pc);
            self.vkCmdDispatch(self.cmd, (pc.M + 63) / 64, 1, 1);
            return;
        }
        const pipe = switch (kind) {
            .iron_int4 => self.pipe_iron4,
            .q8_planar => self.pipe_q8pl,
            .q4_planar => self.pipe_wmma_q4p,
        };
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.WmmaPushConstants), &pc);
        const gx: u32 = (pc.M + 63) / 64;
        const gy: u32 = (pc.N + 63) / 64;
        self.vkCmdDispatch(self.cmd, gx, gy, 1);
    }

    pub fn recordMoeWmma(
        self: *VkContext,
        is_down: bool,
        pc: vk_spv.MoePushConstants,
        n_jobs: u32,
        max_cnt: u32,
    ) void {
        if (n_jobs == 0 or max_cnt == 0) return;
        const pipe = if (is_down) self.pipe_moe_dn else self.pipe_moe_gu;
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.MoePushConstants), &pc);
        const gx: u32 = (pc.M + 63) / 64;
        const gy: u32 = (max_cnt + 31) / 32;
        self.vkCmdDispatch(self.cmd, gx, gy, n_jobs);
    }

    pub fn recordMoeSwiglu(self: *VkContext, pc: vk_spv.SwigluPushConstants) void {
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_swiglu);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.SwigluPushConstants), &pc);
        const gx: u32 = (pc.total_pairs * pc.exp_ff + 255) / 256;
        self.vkCmdDispatch(self.cmd, gx, 1, 1);
    }

    pub fn recordSnakeBeta(self: *VkContext, pc: vk_spv.SnakePushConstants) void {
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_snake);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.SnakePushConstants), &pc);
        const gx: u32 = (pc.total_elems + 255) / 256;
        self.vkCmdDispatch(self.cmd, gx, 1, 1);
    }

    pub fn recordIm2Col3x3(self: *VkContext, pc: vk_spv.Im2Col3x3PushConstants) void {
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_im2col3x3);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.Im2Col3x3PushConstants), &pc);
        const tot: u32 = pc.cur_h * pc.W * 9 * pc.C;
        const gx: u32 = (tot + 255) / 256;
        self.vkCmdDispatch(self.cmd, gx, 1, 1);
    }

    pub fn recordTconvIm2Col(self: *VkContext, pc: vk_spv.TconvIm2ColPushConstants) void {
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_tconv_im2col);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.TconvIm2ColPushConstants), &pc);
        const tot: u32 = pc.cur_h * pc.W * pc.n_ky * pc.n_kx * pc.C;
        const gx: u32 = (tot + 255) / 256;
        self.vkCmdDispatch(self.cmd, gx, 1, 1);
    }

    pub fn recordMoeReduce(self: *VkContext, pc: vk_spv.ReducePushConstants) void {
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_reduce);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.ReducePushConstants), &pc);
        const gx: u32 = (pc.N * pc.hidden + 255) / 256;
        self.vkCmdDispatch(self.cmd, gx, 1, 1);
    }

    pub fn recordHcSilu(self: *VkContext, pc: vk_spv.HcSiluPushConstants) void {
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_hc_silu);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.HcSiluPushConstants), &pc);
        const gx: u32 = (pc.N * 256 + 255) / 256;
        self.vkCmdDispatch(self.cmd, gx, 1, 1);
    }

    pub fn recordHcOutMix(self: *VkContext, pc: vk_spv.HcOutMixPushConstants) void {
        self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_hc_outmix);
        self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(vk_spv.HcOutMixPushConstants), &pc);
        const gx: u32 = (pc.N * pc.hidden + 255) / 256;
        self.vkCmdDispatch(self.cmd, gx, 1, 1);
    }

    pub fn flashAttnPipeline(self: *const VkContext, kv_mode: u32) error{ UnsupportedKvMode, FlashAttnPipelineUnavailable }!VkPipeline {
        if (kv_mode > 1) return error.UnsupportedKvMode;
        if (kv_mode == 1) {
            if (!self.supports_wmma or self.pipe_flash_attn_q8 == VK_NULL_HANDLE) {
                return error.FlashAttnPipelineUnavailable;
            }
            return self.pipe_flash_attn_q8;
        }
        if (self.pipe_flash_attn == VK_NULL_HANDLE) return error.FlashAttnPipelineUnavailable;
        return self.pipe_flash_attn;
    }

    /// Causal flash-attention for one prefill chunk (`emitFlashAttnPrefill` WMMA or `.spv` fallback).
    pub fn recordFlashAttn(self: *VkContext, pc: FlashAttnPushConstants) void {
        if (pc.kv_mode != 0 and (!self.supports_wmma or self.pipe_flash_attn_q8 == VK_NULL_HANDLE)) {
            @panic("VkContext.recordFlashAttn called with kv_mode != 0 without WMMA Q8_32 pipeline support");
        }
        const pipe = self.flashAttnPipeline(pc.kv_mode) catch |err| switch (err) {
            error.UnsupportedKvMode => @panic("VkContext.recordFlashAttn called with unsupported kv_mode"),
            error.FlashAttnPipelineUnavailable => @panic("VkContext.recordFlashAttn called with unavailable flash-attention pipeline"),
        };
        if (self.supports_wmma) {
            self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(FlashAttnPushConstants), &pc);
            self.vkCmdDispatch(self.cmd, 2, (pc.n + 3) / 4, 1);
        } else {
            const LegacyFlashAttnPC = extern struct {
                q_addr: u64,
                g_addr: u64,
                kk_addr: u64,
                kv_addr: u64,
                mo_addr: u64,
                n: u32,
                pos0: u32,
                invs: f32,
            };
            const leg = LegacyFlashAttnPC{
                .q_addr = pc.q_addr,
                .g_addr = pc.g_addr,
                .kk_addr = pc.kk_addr,
                .kv_addr = pc.kv_addr,
                .mo_addr = pc.mo_addr,
                .n = pc.n,
                .pos0 = pc.pos0,
                .invs = pc.invs,
            };
            self.vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            self.vkCmdPushConstants(self.cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(LegacyFlashAttnPC), &leg);
            self.vkCmdDispatch(self.cmd, (pc.n + 7) / 8, 2, 1);
        }
    }

    pub fn submitAsync(self: *VkContext) !void {
        if (!self.recording) return;
        if (self.vkEndCommandBuffer(self.cmd) != VK_SUCCESS) return error.VulkanEndCmdFailed;
        self.recording = false;

        const fences = [1]VkFence{self.fence};
        if (self.vkResetFences(self.device, 1, &fences) != VK_SUCCESS) return error.VulkanResetFenceFailed;

        const cmds = [1]VkCommandBuffer{self.cmd};
        const si = [1]VkSubmitInfo{.{ .commandBufferCount = 1, .pCommandBuffers = &cmds }};
        if (self.vkQueueSubmit(self.queue, 1, &si, self.fence) != VK_SUCCESS) return error.VulkanSubmitFailed;
        self.submitted = true;
    }

    pub fn waitIdle(self: *VkContext) !void {
        if (!self.submitted) return;
        const fences = [1]VkFence{self.fence};
        if (self.vkWaitForFences(self.device, 1, &fences, 1, std.math.maxInt(u64)) != VK_SUCCESS) return error.VulkanWaitFailed;
        self.submitted = false;
    }
};

// =============================================================================
// Live Silicon Verification Benchmark: `trihelix bench-vk`
// =============================================================================

fn nowUs(freq: i64) f64 {
    var c: i64 = 0;
    _ = hrx.win.QueryPerformanceCounter(&c);
    return @as(f64, @floatFromInt(c)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
}

fn fillRandF32(dst: []f32, seed_in: u64, scale: f32) void {
    var s = seed_in;
    for (dst) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: i32 = @as(i32, @intCast((s >> 40) & 0xFFFF)) - 32768;
        v.* = @as(f32, @floatFromInt(u)) * (scale / 32768.0);
    }
}

pub fn runBenchVk(allocator: std.mem.Allocator) !void {
    if (comptime !is_supported) return error.UnsupportedPlatform;
    var freq: i64 = 1;
    _ = hrx.win.QueryPerformanceFrequency(&freq);

    var vk = try VkContext.init(allocator);
    defer vk.deinit();

    std.debug.print(
        "[bench-vk] Device: {s} | ext_mem_host={} (align={d} B) | WMMA pipelines: COMPILED OK\n",
        .{ vk.deviceName(), vk.has_ext_host, vk.min_host_align },
    );
    for (0..vk.mem_props.memoryTypeCount) |i| {
        const mt = vk.mem_props.memoryTypes[i];
        const fl = mt.propertyFlags;
        if ((fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 or i == 0) {
            std.debug.print("[bench-vk]   memType[{d}]: heap={d} ({d:.1} GiB) flags=0x{x} (dev={} hvis={} hcoh={} hcache={})\n", .{
                i, mt.heapIndex, @as(f64, @floatFromInt(vk.mem_props.memoryHeaps[mt.heapIndex].size)) / (1024.0 * 1024.0 * 1024.0),
                fl, (fl & 1) != 0, (fl & 2) != 0, (fl & 4) != 0, (fl & 8) != 0,
            });
        }
    }

    // 1. Test zero-copy VK_EXT_external_memory_host on VirtualAlloc memory!
    const test_host_len: usize = 16 * 1024 * 1024;
    const va_ptr = hrx.win.VirtualAlloc(null, test_host_len, hrx.win.MEM_COMMIT | hrx.win.MEM_RESERVE, hrx.win.PAGE_READWRITE);
    if (va_ptr) |vp| {
        defer _ = hrx.win.VirtualFree(vp, 0, hrx.win.MEM_RELEASE);
        if (vk.tryImportHostMemory(@ptrCast(vp), test_host_len)) |imp_val| {
            var imp = imp_val;
            std.debug.print("[bench-vk] Zero-copy VirtualAlloc host import: PASS (gpu_addr=0x{x})\n", .{imp.gpu_addr});
            vk.freeBuffer(&imp);
        } else {
            std.debug.print("[bench-vk] Zero-copy VirtualAlloc host import: UNAVAILABLE (fallback to unified HOST_VISIBLE)\n", .{});
        }
    }

    // 2. Live parity + throughput benchmark across key Qwen4-35B-A3B prefill shapes!
    const Case = struct {
        name: []const u8,
        kind: vk_spv.WeightKind,
        M: usize,
        N: usize,
        K: usize,
        mi: usize,
    };
    const cases = [_]Case{
        .{ .name = "QKV_12288x2048_IRON4_N512", .kind = .iron_int4, .M = 12288, .N = 512, .K = 2048, .mi = 8 },
        .{ .name = "Out_2048x4096_IRON4_N512", .kind = .iron_int4, .M = 2048, .N = 512, .K = 4096, .mi = 4 },
        .{ .name = "MoE_GU_1024x2048_IRON4_N32", .kind = .iron_int4, .M = 1024, .N = 32, .K = 2048, .mi = 8 },
        .{ .name = "MoE_DN_2048x512_IRON4_N32", .kind = .iron_int4, .M = 2048, .N = 32, .K = 512, .mi = 32 },
        .{ .name = "HC_down_272x8192_Q8PL_N512", .kind = .q8_planar, .M = 272, .N = 512, .K = 8192, .mi = 272 },
        .{ .name = "HC_up_8192x256_Q8PL_N512", .kind = .q8_planar, .M = 8192, .N = 512, .K = 256, .mi = 8192 },
        .{ .name = "LFM3_FFN_9216x2048_IRON4_N16", .kind = .iron_int4, .M = 9216, .N = 16, .K = 2048, .mi = 8 },
        .{ .name = "LFM3_LM_128000x2048_Q8PL_N16", .kind = .q8_planar, .M = 128000, .N = 16, .K = 2048, .mi = 128000 },
        .{ .name = "Qwen4_QKV_12288x2048_IRON4_N8", .kind = .iron_int4, .M = 12288, .N = 8, .K = 2048, .mi = 8 },
    };

    for (cases) |cs| {
        const w_bytes = if (cs.kind == .iron_int4)
            iron.matrixBytes(cs.M, cs.K)
        else
            cs.M * (cs.K + (cs.K / 32) * 2);

        var b_w = try vk.allocHostBuffer(w_bytes, false);
        defer vk.freeBuffer(&b_w);
        var b_x = try vk.allocHostBuffer(cs.N * cs.K * 2, false);
        defer vk.freeBuffer(&b_x);
        var b_y = try vk.allocHostBuffer(cs.N * cs.M * 4, true);
        defer vk.freeBuffer(&b_y);

        // Populate realistic weights & activations
        const x_f32 = try allocator.alloc(f32, cs.N * cs.K);
        defer allocator.free(x_f32);
        fillRandF32(x_f32, 0x12345678 + cs.M, 1.0);
        const x_f16: [*]f16 = @ptrCast(@alignCast(b_x.ptr.?));
        for (0..cs.N * cs.K) |i| x_f16[i] = @floatCast(x_f32[i]);

        // Quantize first 64 rows from real random floats, tile-copy rest for fast setup
        const sample_m = @min(cs.M, 64);
        const w_ref_f32 = try allocator.alloc(f32, sample_m * cs.K);
        defer allocator.free(w_ref_f32);
        fillRandF32(w_ref_f32, 0x87654321 + cs.K, 0.5);

        if (cs.kind == .iron_int4) {
            iron.quantizeMatrixF32(w_ref_f32, b_w.ptr.?[0..iron.matrixBytes(sample_m, cs.K)], sample_m, cs.K, cs.mi);
            const blk_b = iron.matrixBytes(sample_m, cs.K);
            var off: usize = blk_b;
            while (off < w_bytes) : (off += blk_b) {
                const chunk = @min(blk_b, w_bytes - off);
                @memcpy(b_w.ptr.?[off .. off + chunk], b_w.ptr.?[0..chunk]);
            }
        } else {
            // Build Planar Q8_BF16 directly from w_ref_f32
            const nb = cs.K / 32;
            const sc_ptr: [*]align(1) u16 = @ptrCast(b_w.ptr.? + cs.M * cs.K);
            for (0..cs.M) |r| {
                const sr = r % sample_m;
                for (0..nb) |bk| {
                    var amax: f32 = 0.0;
                    for (0..32) |j| amax = @max(amax, @abs(w_ref_f32[sr * cs.K + bk * 32 + j]));
                    const sc_bf = iron.f32ToBf16(if (amax > 1e-30) amax / 127.0 else 0.0);
                    const sc_eff = iron.bf16ToF32(sc_bf);
                    const inv_sc: f32 = if (sc_eff > 0.0) 1.0 / sc_eff else 0.0;
                    sc_ptr[r * nb + bk] = sc_bf;
                    for (0..32) |j| {
                        const q: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(w_ref_f32[sr * cs.K + bk * 32 + j] * inv_sc))), -128, 127);
                        b_w.ptr.?[r * cs.K + bk * 32 + j] = @intCast(q + 128);
                    }
                }
            }
        }

        const pc = vk_spv.WmmaPushConstants{
            .w_addr = b_w.gpu_addr,
            .x_addr = b_x.gpu_addr,
            .y_addr = b_y.gpu_addr,
            .M = @intCast(cs.M),
            .N = @intCast(cs.N),
            .K = @intCast(cs.K),
            .param = @intCast(cs.mi),
            .y_stride = @intCast(cs.M),
            .m_off = 0,
        };

        // Warmup
        try vk.begin();
        vk.recordWmmaGemm(cs.kind, pc);
        try vk.submitAsync();
        try vk.waitIdle();

        // Verify parity against exact CPU reference on first 4 tokens x first 64 output cols!
        const y_got: [*]const f32 = @ptrCast(@alignCast(b_y.ptr.?));
        var dot_rg: f64 = 0.0;
        var norm_r: f64 = 0.0;
        var norm_g: f64 = 0.0;
        var max_err: f32 = 0.0;
        const check_n = @min(cs.N, 4);
        for (0..check_n) |t| {
            // Use f16-rounded x to isolate kernel parity from f16 cast
            for (0..sample_m) |m| {
                var acc: f32 = 0.0;
                if (cs.kind == .iron_int4) {
                    const ti = m / cs.mi;
                    const lr = m % cs.mi;
                    const tb = iron.tileBytes(cs.mi, cs.K);
                    const t_base = ti * tb;
                    const sc_p: [*]align(1) const u16 = @ptrCast(b_w.ptr.? + t_base + cs.mi * (cs.K / 2));
                    for (0..cs.K / 32) |bk| {
                        const sc = iron.bf16ToF32(sc_p[lr * (cs.K / 32) + bk]);
                        const nib_p = b_w.ptr.? + t_base + lr * (cs.K / 2) + bk * 16;
                        for (0..16) |j| {
                            const bv = nib_p[j];
                            const q0: f32 = (@as(f32, @floatFromInt(bv & 0xF)) - 8.0) * sc;
                            const q1: f32 = (@as(f32, @floatFromInt(bv >> 4)) - 8.0) * sc;
                            acc += @as(f32, @floatCast(x_f16[t * cs.K + bk * 32 + j * 2])) * q0;
                            acc += @as(f32, @floatCast(x_f16[t * cs.K + bk * 32 + j * 2 + 1])) * q1;
                        }
                    }
                } else {
                    const nb = cs.K / 32;
                    const sc_p: [*]align(1) const u16 = @ptrCast(b_w.ptr.? + cs.M * cs.K);
                    for (0..nb) |bk| {
                        const sc = iron.bf16ToF32(sc_p[m * nb + bk]);
                        for (0..32) |j| {
                            const wv: f32 = (@as(f32, @floatFromInt(b_w.ptr.?[m * cs.K + bk * 32 + j])) - 128.0) * sc;
                            acc += @as(f32, @floatCast(x_f16[t * cs.K + bk * 32 + j])) * wv;
                        }
                    }
                }
                const g = y_got[t * cs.M + m];
                const err = @abs(acc - g);
                if (err > max_err) max_err = err;
                dot_rg += @as(f64, acc) * @as(f64, g);
                norm_r += @as(f64, acc) * @as(f64, acc);
                norm_g += @as(f64, g) * @as(f64, g);
            }
        }
        const cos = dot_rg / (@sqrt(norm_r * norm_g) + 1e-12);

        // Timed 10-dispatch batch
        const reps: usize = 10;
        const t0 = nowUs(freq);
        try vk.begin();
        for (0..reps) |_| vk.recordWmmaGemm(cs.kind, pc);
        try vk.submitAsync();
        try vk.waitIdle();
        const dt_us = (nowUs(freq) - t0) / @as(f64, @floatFromInt(reps));

        const flops = 2.0 * @as(f64, @floatFromInt(cs.M)) * @as(f64, @floatFromInt(cs.N)) * @as(f64, @floatFromInt(cs.K));
        const tflops = flops / (dt_us * 1e6);
        const bw_gbs = @as(f64, @floatFromInt(w_bytes)) / (dt_us * 1e3);
        const status = if (cos > 0.9999) "PASS" else "FAIL";
        std.debug.print(
            "[bench-vk] {s:28} | {d:7.2} us | {d:5.2} TFLOP/s | {d:6.1} GB/s | cos={d:.6} max_err={e:.2} [{s}]\n",
            .{ cs.name, dt_us, tflops, bw_gbs, cos, max_err, status },
        );
    }

    // 3. Test Batched 256-Expert MoE (GU + SwiGLU + DN + Reduce) on 1 full layer (N=512, 8 exp/tok = 4096 pairs)!
    {
        const N_tok: usize = 512;
        const n_exp: usize = 256;
        const top_k: usize = 8;
        const gu_slab: usize = iron.matrixBytes(1024, 2048); // 1,179,648 B
        const dn_slab: usize = iron.matrixBytes(2048, 512); // 589,824 B
        const gu_tot: usize = n_exp * gu_slab; // 301.99 MB
        const dn_tot: usize = n_exp * dn_slab; // 150.99 MB

        // Test VirtualAlloc zero-copy import of full 453 MB MoE layer!
        const va_moe = hrx.win.VirtualAlloc(null, gu_tot + dn_tot, hrx.win.MEM_COMMIT | hrx.win.MEM_RESERVE, hrx.win.PAGE_READWRITE) orelse return error.OutOfMemory;
        defer _ = hrx.win.VirtualFree(va_moe, 0, hrx.win.MEM_RELEASE);
        const va_bytes: [*]u8 = @ptrCast(va_moe);
        var w_ref = try allocator.alloc(f32, 64 * 2048);
        defer allocator.free(w_ref);
        fillRandF32(w_ref, 0xCAFEBABE, 0.25);
        iron.quantizeMatrixF32(w_ref, va_bytes[0..iron.matrixBytes(64, 2048)], 64, 2048, 8);
        const unit_b = iron.matrixBytes(64, 2048);
        var off: usize = unit_b;
        while (off < gu_tot) : (off += unit_b) @memcpy(va_bytes[off .. off + @min(unit_b, gu_tot - off)], va_bytes[0..@min(unit_b, gu_tot - off)]);
        iron.quantizeMatrixF32(w_ref[0 .. 64 * 512], va_bytes[gu_tot .. gu_tot + iron.matrixBytes(64, 512)], 64, 512, 32);
        const dunit_b = iron.matrixBytes(64, 512);
        off = dunit_b;
        while (off < dn_tot) : (off += dunit_b) @memcpy(va_bytes[gu_tot + off .. gu_tot + off + @min(dunit_b, dn_tot - off)], va_bytes[gu_tot .. gu_tot + @min(dunit_b, dn_tot - off)]);

        var imp_moe = vk.tryImportHostMemory(va_bytes, gu_tot + dn_tot) orelse return error.ImportFailed;
        defer vk.freeBuffer(&imp_moe);

        var b_x = try vk.allocHostBuffer(N_tok * 2048 * 2, false);
        defer vk.freeBuffer(&b_x);
        var b_gu = try vk.allocHostBuffer(N_tok * top_k * 1024 * 4, false);
        defer vk.freeBuffer(&b_gu);
        var b_mid = try vk.allocHostBuffer(N_tok * top_k * 512 * 2, false);
        defer vk.freeBuffer(&b_mid);
        var b_dn = try vk.allocHostBuffer(N_tok * top_k * 2048 * 4, false);
        defer vk.freeBuffer(&b_dn);
        var b_jobs = try vk.allocHostBuffer(n_exp * 16, false);
        defer vk.freeBuffer(&b_jobs);
        var b_pairs = try vk.allocHostBuffer(N_tok * top_k * 4, false);
        defer vk.freeBuffer(&b_pairs);
        var b_sw = try vk.allocHostBuffer(N_tok * top_k * 4, false);
        defer vk.freeBuffer(&b_sw);
        var b_bout = try vk.allocHostBuffer(N_tok * 2048 * 4, true);
        defer vk.freeBuffer(&b_bout);

        const xf16: [*]f16 = @ptrCast(@alignCast(b_x.ptr.?));
        for (0..N_tok * 2048) |i| xf16[i] = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05);

        // Assign 16 tokens/expert uniformly across all 256 experts (= 4096 pairs)
        const jobs: [*][4]u32 = @ptrCast(@alignCast(b_jobs.ptr.?));
        const pairs: [*]u32 = @ptrCast(@alignCast(b_pairs.ptr.?));
        const sw: [*]f32 = @ptrCast(@alignCast(b_sw.ptr.?));
        for (0..N_tok * top_k) |i| sw[i] = 0.125;
        for (0..n_exp) |e| {
            jobs[e] = .{ @intCast(e), @intCast(e * 16), 16, 0 };
            for (0..16) |j| {
                const tok = (e * 16 + j) / top_k;
                const sl = (e * 16 + j) % top_k;
                pairs[e * 16 + j] = @intCast(tok * top_k + sl);
            }
        }

        const pc_gu = vk_spv.MoePushConstants{
            .w_base_addr = imp_moe.gpu_addr,
            .x_addr = b_x.gpu_addr,
            .y_addr = b_gu.gpu_addr,
            .jobs_addr = b_jobs.gpu_addr,
            .pairs_addr = b_pairs.gpu_addr,
            .M = 1024,
            .K = 2048,
            .mi = 8,
            .exp_stride_bytes = @intCast(gu_slab),
        };
        const pc_sw = vk_spv.SwigluPushConstants{
            .gu_addr = b_gu.gpu_addr,
            .mid_addr = b_mid.gpu_addr,
            .total_pairs = N_tok * top_k,
            .exp_ff = 512,
        };
        const pc_dn = vk_spv.MoePushConstants{
            .w_base_addr = imp_moe.gpu_addr + gu_tot,
            .x_addr = b_mid.gpu_addr,
            .y_addr = b_dn.gpu_addr,
            .jobs_addr = b_jobs.gpu_addr,
            .pairs_addr = b_pairs.gpu_addr,
            .M = 2048,
            .K = 512,
            .mi = 32,
            .exp_stride_bytes = @intCast(dn_slab),
        };
        const pc_red = vk_spv.ReducePushConstants{
            .dn_addr = b_dn.gpu_addr,
            .slot_w_addr = b_sw.gpu_addr,
            .bout_addr = b_bout.gpu_addr,
            .N = N_tok,
            .hidden = 2048,
        };

        // Warmup
        try vk.begin();
        vk.recordMoeWmma(false, pc_gu, n_exp, 16);
        vk.recordBarrier();
        vk.recordMoeSwiglu(pc_sw);
        vk.recordBarrier();
        vk.recordMoeWmma(true, pc_dn, n_exp, 16);
        vk.recordBarrier();
        vk.recordMoeReduce(pc_red);
        try vk.submitAsync();
        try vk.waitIdle();

        const reps: usize = 5;
        const t0 = nowUs(freq);
        try vk.begin();
        for (0..reps) |_| {
            vk.recordMoeWmma(false, pc_gu, n_exp, 16);
            vk.recordBarrier();
            vk.recordMoeSwiglu(pc_sw);
            vk.recordBarrier();
            vk.recordMoeWmma(true, pc_dn, n_exp, 16);
            vk.recordBarrier();
            vk.recordMoeReduce(pc_red);
            vk.recordBarrier();
        }
        try vk.submitAsync();
        try vk.waitIdle();
        const dt_ms = (nowUs(freq) - t0) / (@as(f64, @floatFromInt(reps)) * 1000.0);
        const bw = @as(f64, @floatFromInt(gu_tot + dn_tot)) / (dt_ms * 1e6);
        const bo_f: [*]const f32 = @ptrCast(@alignCast(b_bout.ptr.?));
        std.debug.print(
            "[bench-vk] Batched_256Exp_MoE_N512(ZC) | {d:6.2} ms/L ({d:.0} ms x40L) | {d:5.1} GB/s | out={d:.4}\n",
            .{ dt_ms, dt_ms * 40.0, bw, bo_f[0] },
        );

        // Compare against DEVICE_LOCAL | HOST_VISIBLE unified buffer on the exact same 256-expert workload!
        var dev_moe = try vk.allocHostBuffer(gu_tot + dn_tot, false);
        defer vk.freeBuffer(&dev_moe);
        @memcpy(dev_moe.ptr.?[0 .. gu_tot + dn_tot], va_bytes[0 .. gu_tot + dn_tot]);
        var pc_gu_d = pc_gu;
        pc_gu_d.w_base_addr = dev_moe.gpu_addr;
        var pc_dn_d = pc_dn;
        pc_dn_d.w_base_addr = dev_moe.gpu_addr + gu_tot;
        try vk.begin();
        vk.recordMoeWmma(false, pc_gu_d, n_exp, 16);
        vk.recordBarrier();
        vk.recordMoeSwiglu(pc_sw);
        vk.recordBarrier();
        vk.recordMoeWmma(true, pc_dn_d, n_exp, 16);
        vk.recordBarrier();
        vk.recordMoeReduce(pc_red);
        try vk.submitAsync();
        try vk.waitIdle();
        const t1 = nowUs(freq);
        try vk.begin();
        for (0..reps) |_| {
            vk.recordMoeWmma(false, pc_gu_d, n_exp, 16);
            vk.recordBarrier();
            vk.recordMoeSwiglu(pc_sw);
            vk.recordBarrier();
            vk.recordMoeWmma(true, pc_dn_d, n_exp, 16);
            vk.recordBarrier();
            vk.recordMoeReduce(pc_red);
            vk.recordBarrier();
        }
        try vk.submitAsync();
        try vk.waitIdle();
        const dt_d = (nowUs(freq) - t1) / (@as(f64, @floatFromInt(reps)) * 1000.0);
        const bw_d = @as(f64, @floatFromInt(gu_tot + dn_tot)) / (dt_d * 1e6);
        std.debug.print(
            "[bench-vk] Batched_256Exp_MoE_N512(DL) | {d:6.2} ms/L ({d:.0} ms x40L) | {d:5.1} GB/s\n",
            .{ dt_d, dt_d * 40.0, bw_d },
        );
    }
}

/// `trihelix bench-vk-attn`: checks both F16 and Q8_32 GPU flash-attention kernels against the F32 CPU reference and times them.
pub fn runBenchFlashAttn(allocator: std.mem.Allocator) !void {
    if (comptime !is_supported) return error.UnsupportedPlatform;
    var freq: i64 = 1;
    _ = hrx.win.QueryPerformanceFrequency(&freq);

    var vk = try VkContext.init(allocator);
    defer vk.deinit();
    if (vk.pipe_flash_attn == VK_NULL_HANDLE) {
        std.debug.print("[bench-vk-attn] flash-attention pipeline unavailable on {s}\n", .{vk.deviceName()});
        return error.FlashAttnPipelineUnavailable;
    }
    std.debug.print(
        "[bench-vk-attn] Device: {s} | wmma={} | q8_32={}\n",
        .{ vk.deviceName(), vk.supports_wmma, vk.pipe_flash_attn_q8 != VK_NULL_HANDLE },
    );

    const n: usize = 256;
    const depths = [_]usize{ 0, 2048, 8192, 24576 };
    const invs: f32 = 1.0 / @sqrt(@as(f32, 256.0));
    const quantizeQ8_32 = struct {
        fn go(dst_q: []i8, dst_sc: []f16, src: []const f32) void {
            const n_blk = src.len / 32;
            for (0..n_blk) |b| {
                const s = src[b * 32 .. (b + 1) * 32];
                var amax: f32 = 0.0;
                for (s) |v| amax = @max(amax, @abs(v));
                const sc_h: f16 = @floatCast(if (amax > 1e-30) amax / 127.0 else 0.0);
                const sc_f: f32 = @floatCast(sc_h);
                const inv: f32 = if (sc_f > 0.0) 1.0 / sc_f else 0.0;
                dst_sc[b] = sc_h;
                for (0..32) |j| {
                    const qv: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(s[j] * inv))), -127, 127);
                    dst_q[b * 32 + j] = @intCast(qv);
                }
            }
        }
    }.go;

    const modes = [_]u32{ 0, 1 };
    for (modes) |kv_mode| {
        if (kv_mode == 1 and (!vk.supports_wmma or vk.pipe_flash_attn_q8 == VK_NULL_HANDLE)) continue;
        const mode_tag: []const u8 = if (kv_mode == 0) "F16  " else "Q8_32";
        const err_limit: f64 = if (kv_mode == 0) 5.0e-4 else 1.5e-2;

        for (depths) |p0| {
            const total = p0 + n;
            var b_q = try vk.allocHostBuffer(n * 4096 * 4, false);
            defer vk.freeBuffer(&b_q);
            var b_g = try vk.allocHostBuffer(n * 4096 * 4, false);
            defer vk.freeBuffer(&b_g);
            var b_mo = try vk.allocHostBuffer(n * 4096 * 4, true);
            defer vk.freeBuffer(&b_mo);

            const kv_bytes = if (kv_mode == 0) total * 512 * 2 else total * 512;
            const sc_bytes = if (kv_mode == 0) 256 else total * 16 * 2;
            var b_kk = try vk.allocHostBuffer(kv_bytes, false);
            defer vk.freeBuffer(&b_kk);
            var b_kv = try vk.allocHostBuffer(kv_bytes, false);
            defer vk.freeBuffer(&b_kv);
            var b_kk_sc = try vk.allocHostBuffer(sc_bytes, false);
            defer vk.freeBuffer(&b_kk_sc);
            var b_kv_sc = try vk.allocHostBuffer(sc_bytes, false);
            defer vk.freeBuffer(&b_kv_sc);

            const q: []f32 = @as([*]f32, @ptrCast(@alignCast(b_q.ptr.?)))[0 .. n * 4096];
            const g: []f32 = @as([*]f32, @ptrCast(@alignCast(b_g.ptr.?)))[0 .. n * 4096];
            const mo: []f32 = @as([*]f32, @ptrCast(@alignCast(b_mo.ptr.?)))[0 .. n * 4096];

            fillRandF32(q, 0x1111 + p0, 1.5);
            fillRandF32(g, 0x2222 + p0, 2.0);
            const tmp_k = try allocator.alloc(f32, total * 512);
            defer allocator.free(tmp_k);
            const tmp_v = try allocator.alloc(f32, total * 512);
            defer allocator.free(tmp_v);
            fillRandF32(tmp_k, 0x3333 + p0, 1.5);
            fillRandF32(tmp_v, 0x4444 + p0, 1.0);

            if (kv_mode == 0) {
                const kk: []f16 = @as([*]f16, @ptrCast(@alignCast(b_kk.ptr.?)))[0 .. total * 512];
                const kv: []f16 = @as([*]f16, @ptrCast(@alignCast(b_kv.ptr.?)))[0 .. total * 512];
                for (tmp_k, 0..) |x, i| kk[i] = @floatCast(x);
                for (tmp_v, 0..) |x, i| kv[i] = @floatCast(x);
            } else {
                const kk_q: []i8 = @as([*]i8, @ptrCast(b_kk.ptr.?))[0 .. total * 512];
                const kv_q: []i8 = @as([*]i8, @ptrCast(b_kv.ptr.?))[0 .. total * 512];
                const kk_sc: []f16 = @as([*]f16, @ptrCast(@alignCast(b_kk_sc.ptr.?)))[0 .. total * 16];
                const kv_sc: []f16 = @as([*]f16, @ptrCast(@alignCast(b_kv_sc.ptr.?)))[0 .. total * 16];
                quantizeQ8_32(kk_q, kk_sc, tmp_k);
                quantizeQ8_32(kv_q, kv_sc, tmp_v);
            }
            @memset(std.mem.sliceAsBytes(mo), 0xFF); // NaN pattern: any unwritten output is detected

            const pc = FlashAttnPushConstants{
                .q_addr = b_q.gpu_addr,
                .g_addr = b_g.gpu_addr,
                .kk_addr = b_kk.gpu_addr,
                .kv_addr = b_kv.gpu_addr,
                .mo_addr = b_mo.gpu_addr,
                .kk_sc_addr = if (kv_mode == 1) b_kk_sc.gpu_addr else 0,
                .kv_sc_addr = if (kv_mode == 1) b_kv_sc.gpu_addr else 0,
                .n = @intCast(n),
                .pos0 = @intCast(p0),
                .invs = invs,
                .kv_mode = kv_mode,
            };

            const reps: usize = 3;
            var best_ms: f64 = 1.0e30;
            for (0..reps + 1) |rep| {
                const t0 = nowUs(freq);
                try vk.begin();
                vk.recordFlashAttn(pc);
                try vk.submitAsync();
                try vk.waitIdle();
                const ms = (nowUs(freq) - t0) / 1000.0;
                if (rep > 0 and ms < best_ms) best_ms = ms;
            }

            // Full NaN scan + sampled F32 CPU reference check
            var nan_cnt: usize = 0;
            for (mo) |x| {
                if (std.math.isNan(x)) nan_cnt += 1;
            }
            var max_err: f64 = 0.0;
            const ts = [_]usize{ 0, n / 2 + 3, n - 1 };
            const hs = [_]usize{ 0, 9, 15 };
            var scores = try allocator.alloc(f64, total + 1);
            defer allocator.free(scores);
            for (ts) |t| {
                for (hs) |h| {
                    const kvh = h >> 3;
                    const n_keys = p0 + t + 1;
                    var mx: f64 = -std.math.inf(f64);
                    for (0..n_keys) |ti| {
                        var d: f64 = 0.0;
                        for (0..256) |i| {
                            const kv_ref: f64 = if (kv_mode == 0)
                                @floatCast(@as(f16, @floatCast(tmp_k[ti * 512 + kvh * 256 + i])))
                            else
                                @floatCast(tmp_k[ti * 512 + kvh * 256 + i]);
                            d += @as(f64, q[t * 4096 + h * 256 + i]) * kv_ref;
                        }
                        scores[ti] = d * @as(f64, invs);
                        if (scores[ti] > mx) mx = scores[ti];
                    }
                    var den: f64 = 0.0;
                    for (0..n_keys) |ti| {
                        scores[ti] = @exp(scores[ti] - mx);
                        den += scores[ti];
                    }
                    for (0..256) |i| {
                        var acc: f64 = 0.0;
                        for (0..n_keys) |ti| {
                            const vv_ref: f64 = if (kv_mode == 0)
                                @floatCast(@as(f16, @floatCast(tmp_v[ti * 512 + kvh * 256 + i])))
                            else
                                @floatCast(tmp_v[ti * 512 + kvh * 256 + i]);
                            acc += scores[ti] * vv_ref;
                        }
                        const gate = 1.0 / (1.0 + @exp(-@as(f64, g[t * 4096 + h * 256 + i])));
                        const want = acc / den * gate;
                        const err = @abs(want - @as(f64, mo[t * 4096 + h * 256 + i]));
                        if (err > max_err) max_err = err;
                    }
                }
            }

            const flops: f64 = 16.0 * 1024.0 * (@as(f64, @floatFromInt(n * p0)) + @as(f64, @floatFromInt(n * (n + 1))) / 2.0);
            const gflops = flops / (best_ms * 1.0e6);
            std.debug.print(
                "[bench-vk-attn] [{s}] depth={d:>6} n={d} | {d:8.2} ms | {d:7.1} GFLOPS | {d:6.0} tok/s-equiv(1L) | max_abs_err={e:.2} nan={d} {s}\n",
                .{ mode_tag, p0, n, best_ms, gflops, @as(f64, @floatFromInt(n)) * 1000.0 / best_ms, max_err, nan_cnt, if (max_err <= err_limit and nan_cnt == 0) "PASS" else "FAIL" },
            );
        }
    }
}

test "vk_gpu FlashAttnPushConstants ABI layout and kv_mode validation" {
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(FlashAttnPushConstants));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(FlashAttnPushConstants, "q_addr"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(FlashAttnPushConstants, "g_addr"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(FlashAttnPushConstants, "kk_addr"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(FlashAttnPushConstants, "kv_addr"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(FlashAttnPushConstants, "mo_addr"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(FlashAttnPushConstants, "kk_sc_addr"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(FlashAttnPushConstants, "kv_sc_addr"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(FlashAttnPushConstants, "n"));
    try std.testing.expectEqual(@as(usize, 60), @offsetOf(FlashAttnPushConstants, "pos0"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(FlashAttnPushConstants, "invs"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(FlashAttnPushConstants, "kv_mode"));

    const pc = FlashAttnPushConstants{
        .q_addr = 1,
        .g_addr = 2,
        .kk_addr = 3,
        .kv_addr = 4,
        .mo_addr = 5,
        .n = 256,
        .pos0 = 0,
        .invs = 0.0625,
    };
    try std.testing.expectEqual(@as(u64, 0), pc.kk_sc_addr);
    try std.testing.expectEqual(@as(u64, 0), pc.kv_sc_addr);
    try std.testing.expectEqual(@as(u32, 0), pc.kv_mode);

    // Verify pipeline selection & fail-loud rejection for unsupported/unavailable kv_mode
    const wmma_ctx = VkContext{
        .supports_wmma = true,
        .pipe_flash_attn = 0x100,
        .pipe_flash_attn_q8 = 0x200,
    };
    try std.testing.expectEqual(@as(VkPipeline, 0x100), try wmma_ctx.flashAttnPipeline(0));
    try std.testing.expectEqual(@as(VkPipeline, 0x200), try wmma_ctx.flashAttnPipeline(1));
    try std.testing.expectError(error.UnsupportedKvMode, wmma_ctx.flashAttnPipeline(2));

    const no_q8_ctx = VkContext{
        .supports_wmma = true,
        .pipe_flash_attn = 0x100,
        .pipe_flash_attn_q8 = VK_NULL_HANDLE,
    };
    try std.testing.expectEqual(@as(VkPipeline, 0x100), try no_q8_ctx.flashAttnPipeline(0));
    try std.testing.expectError(error.FlashAttnPipelineUnavailable, no_q8_ctx.flashAttnPipeline(1));

    const fallback_ctx = VkContext{
        .supports_wmma = false,
        .pipe_flash_attn = 0x100,
        .pipe_flash_attn_q8 = 0x200,
    };
    try std.testing.expectEqual(@as(VkPipeline, 0x100), try fallback_ctx.flashAttnPipeline(0));
    try std.testing.expectError(error.FlashAttnPipelineUnavailable, fallback_ctx.flashAttnPipeline(1));
}

test "VkContext.deinit handles partially initialized context safely" {
    var empty = VkContext{};
    empty.deinit();
    try std.testing.expect(empty.dll == null);
    try std.testing.expect(empty.instance == null);
    try std.testing.expect(empty.device == null);
}

pub fn envFlagOn(comptime name: [*:0]const u8) bool {
    if (comptime is_windows) {
        var buf: [16]u8 = @splat(0);
        const n = hrx.win.GetEnvironmentVariableA(name, &buf, @intCast(buf.len));
        return n == 1 and buf[0] == '1';
    } else {
        const v = std.c.getenv(name) orelse return false;
        const s = std.mem.span(v);
        return std.mem.eql(u8, s, "1");
    }
}

pub fn envNoVk() bool {
    if (comptime is_windows) {
        var buf: [16]u8 = @splat(0);
        const n = hrx.win.GetEnvironmentVariableA("TRIHELIX_NO_VK", &buf, @intCast(buf.len));
        return n == 1 and buf[0] == '1';
    } else {
        const v = std.c.getenv("TRIHELIX_NO_VK") orelse return false;
        const s = std.mem.span(v);
        return std.mem.eql(u8, s, "1");
    }
}

pub const VkQ8GemmRunner = struct {
    a: std.mem.Allocator,
    vk: *VkContext,
    weights: std.AutoHashMap(usize, VkBufferObj),
    no_zc: std.AutoHashMap(usize, void),
    x_f16: VkBufferObj = .{},
    x_cap: usize = 0,
    y_f32: VkBufferObj = .{},
    y_cap: usize = 0,
    gu_f32: VkBufferObj = .{},
    gu_cap: usize = 0,
    mid_f16: VkBufferObj = .{},
    mid_cap: usize = 0,
    imported_cnt: usize = 0,
    shadow_cnt: usize = 0,

    pub fn init(a: std.mem.Allocator, vk: *VkContext) VkQ8GemmRunner {
        return .{
            .a = a,
            .vk = vk,
            .weights = std.AutoHashMap(usize, VkBufferObj).init(a),
            .no_zc = std.AutoHashMap(usize, void).init(a),
        };
    }

    pub fn deinit(self: *VkQ8GemmRunner) void {
        var it = self.weights.valueIterator();
        while (it.next()) |buf_ptr| {
            self.vk.freeBuffer(buf_ptr);
        }
        self.weights.deinit();
        self.no_zc.deinit();
        self.vk.freeBuffer(&self.x_f16);
        self.vk.freeBuffer(&self.y_f32);
        self.vk.freeBuffer(&self.gu_f32);
        self.vk.freeBuffer(&self.mid_f16);
    }

    pub fn canZeroCopy(self: *VkQ8GemmRunner, w_q8p: []const u8) bool {
        const key = @intFromPtr(w_q8p.ptr);
        if (self.weights.get(key)) |b| return b.imported;
        if (self.no_zc.contains(key)) return false;
        // Fast 4 KB probe avoids ~250 ms WDDM page-pinning failure on huge read-only mmap slabs (e.g. 640 MB MoE experts).
        if (w_q8p.len > 65536) {
            if (self.vk.tryImportHostMemory(w_q8p.ptr, 4096)) |probe_buf| {
                var pb = probe_buf;
                self.vk.freeBuffer(&pb);
            } else {
                self.no_zc.put(key, {}) catch {};
                return false;
            }
        }
        if (self.vk.tryImportHostMemory(w_q8p.ptr, w_q8p.len)) |imp| {
            self.imported_cnt += 1;
            self.weights.put(key, imp) catch {
                var tmp = imp;
                self.vk.freeBuffer(&tmp);
                return false;
            };
            return true;
        }
        self.no_zc.put(key, {}) catch {};
        return false;
    }

    pub fn getWeightAddr(self: *VkQ8GemmRunner, w_q8p: []const u8) !u64 {
        const key = @intFromPtr(w_q8p.ptr);
        if (self.weights.get(key)) |b| return b.gpu_addr;
        const buf = if (!self.no_zc.contains(key)) blk_try: {
            if (self.vk.tryImportHostMemory(w_q8p.ptr, w_q8p.len)) |imp| {
                self.imported_cnt += 1;
                break :blk_try imp;
            }
            self.no_zc.put(key, {}) catch {};
            self.shadow_cnt += 1;
            var b = try self.vk.allocHostBuffer(w_q8p.len, false);
            @memcpy(b.ptr.?[0..w_q8p.len], w_q8p);
            break :blk_try b;
        } else blk_sh: {
            self.shadow_cnt += 1;
            var b = try self.vk.allocHostBuffer(w_q8p.len, false);
            @memcpy(b.ptr.?[0..w_q8p.len], w_q8p);
            break :blk_sh b;
        };
        try self.weights.put(key, buf);
        return buf.gpu_addr;
    }

    pub fn gemmPlanarQ8(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w_q8p: []const u8,
        bias: ?[]const f32,
        x: []const f32,
        out: []f32,
        S: usize,
        M: usize,
        K: usize,
    ) !void {
        if (S == 0 or M == 0 or K == 0) return;
        const x_bytes = S * K * 2;
        if (x_bytes > self.x_cap) {
            self.vk.freeBuffer(&self.x_f16);
            const cap = std.mem.alignForward(usize, x_bytes, 4096);
            self.x_f16 = try self.vk.allocHostBuffer(cap, false);
            self.x_cap = cap;
        }
        const y_bytes = S * M * 4;
        if (y_bytes > self.y_cap) {
            self.vk.freeBuffer(&self.y_f32);
            const cap = std.mem.alignForward(usize, y_bytes, 4096);
            self.y_f32 = try self.vk.allocHostBuffer(cap, true);
            self.y_cap = cap;
        }

        const xf16: [*]f16 = @ptrCast(@alignCast(self.x_f16.ptr.?));
        const F32ToF16Ctx = struct {
            src: []const f32,
            dst: [*]f16,
            K: usize,
            fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (s0..s1) |s| {
                    q4.storeF32ToF16(c.dst[s * c.K .. (s + 1) * c.K], c.src[s * c.K .. (s + 1) * c.K]);
                }
            }
        };
        const fctx = F32ToF16Ctx{ .src = x, .dst = xf16, .K = K };
        if (S >= 16) {
            pool.parallelForStep(S, 1, F32ToF16Ctx.run, @ptrCast(&fctx));
        } else {
            F32ToF16Ctx.run(0, S, @ptrCast(&fctx));
        }

        const w_addr = try self.getWeightAddr(w_q8p);
        try self.vk.begin();
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = w_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(M),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(M),
            .y_stride = @intCast(M),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        if (bias) |bv| {
            const CopyBiasCtx = struct {
                src: [*]const f32,
                dst: []f32,
                b: []const f32,
                M: usize,
                fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const V16 = @Vector(16, f32);
                    for (s0..s1) |s| {
                        const sr = c.src[s * c.M .. (s + 1) * c.M];
                        const dr = c.dst[s * c.M .. (s + 1) * c.M];
                        var m: usize = 0;
                        while (m + 16 <= c.M) : (m += 16) {
                            const va: V16 = sr[m..][0..16].*;
                            const vb: V16 = c.b[m..][0..16].*;
                            dr[m..][0..16].* = va + vb;
                        }
                        while (m < c.M) : (m += 1) dr[m] = sr[m] + c.b[m];
                    }
                }
            };
            const cctx = CopyBiasCtx{ .src = yf32, .dst = out, .b = bv, .M = M };
            if (S >= 16) {
                pool.parallelForStep(S, 1, CopyBiasCtx.run, @ptrCast(&cctx));
            } else {
                CopyBiasCtx.run(0, S, @ptrCast(&cctx));
            }
        } else {
            @memcpy(out[0 .. S * M], yf32[0 .. S * M]);
        }
    }

    pub fn gemmPlanarQ4(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w_q4p: []const u8,
        x: []const f32,
        out: []f32,
        S: usize,
        M: usize,
        K: usize,
    ) !void {
        if (S == 0 or M == 0 or K == 0) return;
        try self.ensureX(S, K);
        try self.ensureY(S * M);
        self.uploadXF16(pool, x, S, K);

        const w_addr = try self.getWeightAddr(w_q4p);
        try self.vk.begin();
        self.vk.recordWmmaGemm(.q4_planar, .{
            .w_addr = w_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(M),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(M),
            .y_stride = @intCast(M),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        @memcpy(out[0 .. S * M], yf32[0 .. S * M]);
    }

    pub fn gemmIronInt4(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w_iron: []const u8,
        x: []const f32,
        out: []f32,
        S: usize,
        M: usize,
        K: usize,
        mi: usize,
    ) !void {
        if (S == 0 or M == 0 or K == 0) return;
        try self.ensureX(S, K);
        try self.ensureY(S * M);
        self.uploadXF16(pool, x, S, K);

        const w_addr = try self.getWeightAddr(w_iron);
        try self.vk.begin();
        self.vk.recordWmmaGemm(.iron_int4, .{
            .w_addr = w_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(M),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(mi),
            .y_stride = @intCast(M),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        @memcpy(out[0 .. S * M], yf32[0 .. S * M]);
    }

    /// Batched 2-projection IRON INT4 GEMM sharing input x in a single command buffer.
    pub fn gemmPairIronInt4(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w1: []const u8,
        out1: []f32,
        M1: usize,
        w2: []const u8,
        out2: []f32,
        M2: usize,
        x: []const f32,
        S: usize,
        K: usize,
        mi: usize,
    ) !void {
        if (S == 0 or K == 0) return;
        try self.ensureX(S, K);
        try self.ensureY(S * (M1 + M2));
        self.uploadXF16(pool, x, S, K);

        const w1_addr = try self.getWeightAddr(w1);
        const w2_addr = try self.getWeightAddr(w2);
        const off2_bytes: u64 = @intCast(S * M1 * 4);

        try self.vk.begin();
        self.vk.recordWmmaGemm(.iron_int4, .{
            .w_addr = w1_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(M1),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(mi),
            .y_stride = @intCast(M1),
            .m_off = 0,
        });
        self.vk.recordWmmaGemm(.iron_int4, .{
            .w_addr = w2_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr + off2_bytes,
            .M = @intCast(M2),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(mi),
            .y_stride = @intCast(M2),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        @memcpy(out1[0 .. S * M1], yf32[0 .. S * M1]);
        @memcpy(out2[0 .. S * M2], yf32[S * M1 .. S * (M1 + M2)]);
    }

    pub const MoeBatchSpan = struct {
        expert_idx: usize,
        x_row_off: usize,
        y_row_off: usize,
        count: usize,
    };

    /// Execute ALL active routed experts for a prefill chunk in ONE Vulkan command buffer submit
    /// over a single 4096B-aligned zero-copy base weight tensor (`base_w_q4p`).
    pub fn moeBatchPlanarQ4(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        base_w_q4p: []const u8,
        expert_byte_stride: usize,
        x_pack: []const f32,
        out_y: []f32,
        spans: []const MoeBatchSpan,
        total_rows: usize,
        M: usize,
        K: usize,
    ) !void {
        if (total_rows == 0 or spans.len == 0 or M == 0 or K == 0) return;
        try self.ensureX(total_rows, K);
        try self.ensureY(total_rows * M);
        self.uploadXF16(pool, x_pack, total_rows, K);

        const base_w_addr = try self.getWeightAddr(base_w_q4p);
        try self.vk.begin();
        for (spans) |sp| {
            if (sp.count == 0) continue;
            self.vk.recordWmmaGemm(.q4_planar, .{
                .w_addr = base_w_addr + sp.expert_idx * expert_byte_stride,
                .x_addr = self.x_f16.gpu_addr + sp.x_row_off * K * 2,
                .y_addr = self.y_f32.gpu_addr + sp.y_row_off * M * 4,
                .M = @intCast(M),
                .N = @intCast(sp.count),
                .K = @intCast(K),
                .param = @intCast(M),
                .y_stride = @intCast(M),
                .m_off = 0,
            });
        }
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        @memcpy(out_y[0 .. total_rows * M], yf32[0 .. total_rows * M]);
    }

    /// Launch async Vulkan WMMA for rows `[m_off .. m_off + m_vk)` of `[full_M, K]` so Zen 5 CPU computes `[m_vk..]` concurrently!
    pub fn beginGemmSplitAsync(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        kind: vk_spv.WeightKind,
        w_planar: []const u8,
        x: []const f32,
        full_M: usize,
        m_off: usize,
        m_vk: usize,
        S: usize,
        K: usize,
    ) !void {
        if (S == 0 or m_vk == 0 or K == 0) return;
        try self.ensureX(S, K);
        try self.ensureY(S * m_vk);
        self.uploadXF16(pool, x, S, K);
        const w_addr = try self.getWeightAddr(w_planar);
        try self.vk.begin();
        self.vk.recordWmmaGemm(kind, .{
            .w_addr = w_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(m_vk),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(full_M),
            .y_stride = @intCast(m_vk),
            .m_off = @intCast(m_off),
        });
        try self.vk.submitAsync();
    }

    pub fn finishGemmSplit(
        self: *VkQ8GemmRunner,
        out: []f32,
        full_M: usize,
        m_off: usize,
        m_vk: usize,
        S: usize,
        accumulate: bool,
    ) !void {
        if (S == 0 or m_vk == 0) return;
        try self.vk.waitIdle();
        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        for (0..S) |s| {
            const src = yf32[s * m_vk .. (s + 1) * m_vk];
            const dst = out[s * full_M + m_off ..][0..m_vk];
            if (accumulate) {
                for (0..m_vk) |i| dst[i] += src[i];
            } else {
                @memcpy(dst, src);
            }
        }
    }

    fn ensureX(self: *VkQ8GemmRunner, S: usize, K: usize) !void {
        const x_bytes = S * K * 2;
        if (x_bytes > self.x_cap) {
            self.vk.freeBuffer(&self.x_f16);
            const cap = std.mem.alignForward(usize, x_bytes, 4096);
            self.x_f16 = try self.vk.allocHostBuffer(cap, false);
            self.x_cap = cap;
        }
    }

    fn ensureY(self: *VkQ8GemmRunner, elems: usize) !void {
        const y_bytes = elems * 4;
        if (y_bytes > self.y_cap) {
            self.vk.freeBuffer(&self.y_f32);
            const cap = std.mem.alignForward(usize, y_bytes, 4096);
            self.y_f32 = try self.vk.allocHostBuffer(cap, true);
            self.y_cap = cap;
        }
    }

    fn uploadXF16(self: *VkQ8GemmRunner, pool: *q4.ThreadPool, x: []const f32, S: usize, K: usize) void {
        const xf16: [*]f16 = @ptrCast(@alignCast(self.x_f16.ptr.?));
        const F32ToF16Ctx = struct {
            src: []const f32,
            dst: [*]f16,
            K: usize,
            fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (s0..s1) |s| {
                    q4.storeF32ToF16(c.dst[s * c.K .. (s + 1) * c.K], c.src[s * c.K .. (s + 1) * c.K]);
                }
            }
        };
        const fctx = F32ToF16Ctx{ .src = x, .dst = xf16, .K = K };
        if (S >= 16) {
            pool.parallelForStep(S, 1, F32ToF16Ctx.run, @ptrCast(&fctx));
        } else {
            F32ToF16Ctx.run(0, S, @ptrCast(&fctx));
        }
    }

    /// Batched 2-projection GEMM sharing input x in a single command buffer.
    pub fn gemmPair(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w1: []const u8,
        out1: []f32,
        M1: usize,
        w2: []const u8,
        out2: []f32,
        M2: usize,
        x: []const f32,
        S: usize,
        K: usize,
    ) !void {
        if (S == 0 or K == 0) return;
        try self.ensureX(S, K);
        try self.ensureY(S * (M1 + M2));
        self.uploadXF16(pool, x, S, K);

        const w1_addr = try self.getWeightAddr(w1);
        const w2_addr = try self.getWeightAddr(w2);
        const off2_bytes: u64 = @intCast(S * M1 * 4);

        try self.vk.begin();
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = w1_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(M1),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(M1),
            .y_stride = @intCast(M1),
            .m_off = 0,
        });
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = w2_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr + off2_bytes,
            .M = @intCast(M2),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(M2),
            .y_stride = @intCast(M2),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        @memcpy(out1[0 .. S * M1], yf32[0 .. S * M1]);
        @memcpy(out2[0 .. S * M2], yf32[S * M1 .. S * (M1 + M2)]);
    }

    /// Batched 3-projection GEMM sharing input x in a single command buffer.
    pub fn gemmTriple(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w1: []const u8,
        out1: []f32,
        M1: usize,
        w2: []const u8,
        out2: []f32,
        M2: usize,
        w3: []const u8,
        out3: []f32,
        M3: usize,
        x: []const f32,
        S: usize,
        K: usize,
    ) !void {
        if (S == 0 or K == 0) return;
        try self.ensureX(S, K);
        try self.ensureY(S * (M1 + M2 + M3));
        self.uploadXF16(pool, x, S, K);

        const w1_addr = try self.getWeightAddr(w1);
        const w2_addr = try self.getWeightAddr(w2);
        const w3_addr = try self.getWeightAddr(w3);
        const off2: u64 = @intCast(S * M1 * 4);
        const off3: u64 = @intCast(S * (M1 + M2) * 4);

        try self.vk.begin();
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = w1_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(M1),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(M1),
            .y_stride = @intCast(M1),
            .m_off = 0,
        });
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = w2_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr + off2,
            .M = @intCast(M2),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(M2),
            .y_stride = @intCast(M2),
            .m_off = 0,
        });
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = w3_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr + off3,
            .M = @intCast(M3),
            .N = @intCast(S),
            .K = @intCast(K),
            .param = @intCast(M3),
            .y_stride = @intCast(M3),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        @memcpy(out1[0 .. S * M1], yf32[0 .. S * M1]);
        @memcpy(out2[0 .. S * M2], yf32[S * M1 .. S * (M1 + M2)]);
        @memcpy(out3[0 .. S * M3], yf32[S * (M1 + M2) .. S * (M1 + M2 + M3)]);
    }

    /// Fused SwiGLU MLP on GPU: gate + up -> barrier -> SiLU(gate)*up (f16) -> barrier -> down.
    pub fn gemmFusedMlp(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w_gate: []const u8,
        w_up: []const u8,
        w_down: []const u8,
        x: []const f32,
        out: []f32,
        S: usize,
        H: usize,
        FF: usize,
    ) !void {
        if (S == 0 or H == 0 or FF == 0) return;
        try self.ensureX(S, H);
        try self.ensureY(S * H);

        const gu_bytes = S * 2 * FF * 4;
        if (gu_bytes > self.gu_cap) {
            self.vk.freeBuffer(&self.gu_f32);
            const cap = std.mem.alignForward(usize, gu_bytes, 4096);
            self.gu_f32 = try self.vk.allocHostBuffer(cap, false);
            self.gu_cap = cap;
        }
        const mid_bytes = S * FF * 2;
        if (mid_bytes > self.mid_cap) {
            self.vk.freeBuffer(&self.mid_f16);
            const cap = std.mem.alignForward(usize, mid_bytes, 4096);
            self.mid_f16 = try self.vk.allocHostBuffer(cap, false);
            self.mid_cap = cap;
        }

        self.uploadXF16(pool, x, S, H);

        const wg_addr = try self.getWeightAddr(w_gate);
        const wu_addr = try self.getWeightAddr(w_up);
        const wd_addr = try self.getWeightAddr(w_down);
        const up_off_bytes: u64 = @as(u64, FF) * 4;

        try self.vk.begin();
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = wg_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.gu_f32.gpu_addr,
            .M = @intCast(FF),
            .N = @intCast(S),
            .K = @intCast(H),
            .param = @intCast(FF),
            .y_stride = @intCast(2 * FF),
            .m_off = 0,
        });
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = wu_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.gu_f32.gpu_addr + up_off_bytes,
            .M = @intCast(FF),
            .N = @intCast(S),
            .K = @intCast(H),
            .param = @intCast(FF),
            .y_stride = @intCast(2 * FF),
            .m_off = 0,
        });
        self.vk.recordBarrier();
        self.vk.recordMoeSwiglu(.{
            .gu_addr = self.gu_f32.gpu_addr,
            .mid_addr = self.mid_f16.gpu_addr,
            .total_pairs = @intCast(S),
            .exp_ff = @intCast(FF),
        });
        self.vk.recordBarrier();
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = wd_addr,
            .x_addr = self.mid_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(H),
            .N = @intCast(S),
            .K = @intCast(FF),
            .param = @intCast(H),
            .y_stride = @intCast(H),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        @memcpy(out[0 .. S * H], yf32[0 .. S * H]);
    }

    /// GPU-resident SnakeBeta + 3x3 im2col + Q8 Planar GEMM (eliminates CPU sin() and CPU im2col).
    pub fn snakeAndConv2d3x3Q8(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        x_in: []const f32,
        alpha: []const f32,
        inv_beta: []const f32,
        w_q8p: []const u8,
        bias: ?[]const f32,
        out: []f32,
        H: usize,
        W: usize,
        C_in: usize,
        C_out: usize,
    ) !void {
        const S = H * W;
        const K = 9 * C_in;
        if (S == 0 or C_in == 0 or C_out == 0) return;

        // gu_f32 holds x_in [S * C_in] f32 on GPU; x_f16 holds im2col [S * 9 * C_in] f16
        const in_bytes = S * C_in * 4;
        if (in_bytes > self.gu_cap) {
            self.vk.freeBuffer(&self.gu_f32);
            const cap = std.mem.alignForward(usize, in_bytes, 4096);
            self.gu_f32 = try self.vk.allocHostBuffer(cap, false);
            self.gu_cap = cap;
        }
        const tile_h = @max(@as(usize, 1), @min(H, (16 * 1024 * 1024) / (W * K)));
        try self.ensureX(tile_h * W, K);
        try self.ensureY(S * C_out);

        const gf32: [*]f32 = @ptrCast(@alignCast(self.gu_f32.ptr.?));
        @memcpy(gf32[0 .. S * C_in], x_in[0 .. S * C_in]);

        const a_addr = try self.getWeightAddr(std.mem.sliceAsBytes(alpha));
        const ib_addr = try self.getWeightAddr(std.mem.sliceAsBytes(inv_beta));
        const w_addr = try self.getWeightAddr(w_q8p);

        try self.vk.begin();
        self.vk.recordSnakeBeta(.{
            .x_addr = self.gu_f32.gpu_addr,
            .alpha_addr = a_addr,
            .inv_beta_addr = ib_addr,
            .total_elems = @intCast(S * C_in),
            .W = @intCast(W),
            .C = @intCast(C_in),
        });
        self.vk.recordBarrier();
        var h_start: usize = 0;
        while (h_start < H) : (h_start += tile_h) {
            const cur_h = @min(tile_h, H - h_start);
            const cur_s = cur_h * W;
            const y_off_bytes: u64 = @as(u64, h_start * W * C_out) * 4;
            self.vk.recordIm2Col3x3(.{
                .x_addr = self.gu_f32.gpu_addr,
                .col_addr = self.x_f16.gpu_addr,
                .H = @intCast(H),
                .W = @intCast(W),
                .C = @intCast(C_in),
                .h_start = @intCast(h_start),
                .cur_h = @intCast(cur_h),
            });
            self.vk.recordBarrier();
            self.vk.recordWmmaGemm(.q8_planar, .{
                .w_addr = w_addr,
                .x_addr = self.x_f16.gpu_addr,
                .y_addr = self.y_f32.gpu_addr + y_off_bytes,
                .M = @intCast(C_out),
                .N = @intCast(cur_s),
                .K = @intCast(K),
                .param = @intCast(C_out),
                .y_stride = @intCast(C_out),
                .m_off = 0,
            });
            if (h_start + cur_h < H) self.vk.recordBarrier();
        }
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        if (bias) |bv| {
            const CopyBiasCtx = struct {
                src: [*]const f32,
                dst: []f32,
                b: []const f32,
                M: usize,
                fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const V16 = @Vector(16, f32);
                    for (s0..s1) |s| {
                        const sr = c.src[s * c.M .. (s + 1) * c.M];
                        const dr = c.dst[s * c.M .. (s + 1) * c.M];
                        var m: usize = 0;
                        while (m + 16 <= c.M) : (m += 16) {
                            const va: V16 = sr[m..][0..16].*;
                            const vb: V16 = c.b[m..][0..16].*;
                            dr[m..][0..16].* = va + vb;
                        }
                        while (m < c.M) : (m += 1) dr[m] = sr[m] + c.b[m];
                    }
                }
            };
            const cctx = CopyBiasCtx{ .src = yf32, .dst = out, .b = bv, .M = C_out };
            if (S >= 16) {
                pool.parallelForStep(S, 1, CopyBiasCtx.run, @ptrCast(&cctx));
            } else {
                CopyBiasCtx.run(0, S, @ptrCast(&cctx));
            }
        } else {
            @memcpy(out[0 .. S * C_out], yf32[0 .. S * C_out]);
        }
    }

    /// Upload x [H, W, C] to gu_f32 and run SnakeBeta in-place on GPU before transposed-conv subphases.
    pub fn uploadSnakeForTconv(
        self: *VkQ8GemmRunner,
        x_in: []const f32,
        alpha: []const f32,
        inv_beta: []const f32,
        H: usize,
        W: usize,
        C: usize,
    ) !void {
        const S = H * W;
        const in_bytes = S * C * 4;
        if (in_bytes > self.gu_cap) {
            self.vk.freeBuffer(&self.gu_f32);
            const cap = std.mem.alignForward(usize, in_bytes, 4096);
            self.gu_f32 = try self.vk.allocHostBuffer(cap, false);
            self.gu_cap = cap;
        }
        const gf32: [*]f32 = @ptrCast(@alignCast(self.gu_f32.ptr.?));
        @memcpy(gf32[0 .. S * C], x_in[0 .. S * C]);
        const a_addr = try self.getWeightAddr(std.mem.sliceAsBytes(alpha));
        const ib_addr = try self.getWeightAddr(std.mem.sliceAsBytes(inv_beta));
        try self.vk.begin();
        self.vk.recordSnakeBeta(.{
            .x_addr = self.gu_f32.gpu_addr,
            .alpha_addr = a_addr,
            .inv_beta_addr = ib_addr,
            .total_elems = @intCast(S * C),
            .W = @intCast(W),
            .C = @intCast(C),
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();
    }

    /// Run one transposed-conv subphase using gu_f32 (already SnakeBeta-activated on GPU).
    pub fn tconvSubphaseGemm(
        self: *VkQ8GemmRunner,
        pool: *q4.ThreadPool,
        w_q8p: []const u8,
        bias: ?[]const f32,
        sub_out: []f32,
        H: usize,
        W: usize,
        C: usize,
        h_start: usize,
        cur_h: usize,
        n_ky: usize,
        n_kx: usize,
        dy0: isize,
        dx0: isize,
    ) !void {
        const k_sub = n_ky * n_kx * C;
        const cur_s = cur_h * W;
        try self.ensureX(cur_s, k_sub);
        try self.ensureY(cur_s * C);
        const w_addr = try self.getWeightAddr(w_q8p);

        try self.vk.begin();
        self.vk.recordTconvIm2Col(.{
            .x_addr = self.gu_f32.gpu_addr,
            .col_addr = self.x_f16.gpu_addr,
            .H = @intCast(H),
            .W = @intCast(W),
            .C = @intCast(C),
            .h_start = @intCast(h_start),
            .cur_h = @intCast(cur_h),
            .n_ky = @intCast(n_ky),
            .n_kx = @intCast(n_kx),
            .dy0_u = @bitCast(@as(i32, @intCast(dy0))),
            .dx0_u = @bitCast(@as(i32, @intCast(dx0))),
        });
        self.vk.recordBarrier();
        self.vk.recordWmmaGemm(.q8_planar, .{
            .w_addr = w_addr,
            .x_addr = self.x_f16.gpu_addr,
            .y_addr = self.y_f32.gpu_addr,
            .M = @intCast(C),
            .N = @intCast(cur_s),
            .K = @intCast(k_sub),
            .param = @intCast(C),
            .y_stride = @intCast(C),
            .m_off = 0,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const yf32: [*]const f32 = @ptrCast(@alignCast(self.y_f32.ptr.?));
        if (bias) |bv| {
            const CopyBiasCtx = struct {
                src: [*]const f32,
                dst: []f32,
                b: []const f32,
                M: usize,
                fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const V16 = @Vector(16, f32);
                    for (s0..s1) |s| {
                        const sr = c.src[s * c.M .. (s + 1) * c.M];
                        const dr = c.dst[s * c.M .. (s + 1) * c.M];
                        var m: usize = 0;
                        while (m + 16 <= c.M) : (m += 16) {
                            const va: V16 = sr[m..][0..16].*;
                            const vb: V16 = c.b[m..][0..16].*;
                            dr[m..][0..16].* = va + vb;
                        }
                        while (m < c.M) : (m += 1) dr[m] = sr[m] + c.b[m];
                    }
                }
            };
            const cctx = CopyBiasCtx{ .src = yf32, .dst = sub_out, .b = bv, .M = C };
            if (cur_s >= 16) {
                pool.parallelForStep(cur_s, 1, CopyBiasCtx.run, @ptrCast(&cctx));
            } else {
                CopyBiasCtx.run(0, cur_s, @ptrCast(&cctx));
            }
        } else {
            @memcpy(sub_out[0 .. cur_s * C], yf32[0 .. cur_s * C]);
        }
    }
};

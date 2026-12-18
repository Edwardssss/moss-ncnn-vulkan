// SPDX-License-Identifier: Apache-2.0
#include "runtime.h"

#include <gpu.h>

#include <algorithm>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace moss
{
namespace
{
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

uint64_t query_available_ram(std::string& error)
{
#if defined(_WIN32)
    MEMORYSTATUSEX status = {};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status))
        return static_cast<uint64_t>(status.ullAvailPhys);
#elif defined(__APPLE__)
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_statistics64_data_t stats = {};
    vm_size_t page = 0;
    const mach_port_t host = mach_host_self();
    const bool ok = host_page_size(host, &page) == KERN_SUCCESS
        && host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (ok)
        return static_cast<uint64_t>(stats.free_count + stats.inactive_count / 2) * page;
#elif defined(__linux__)
    std::ifstream file("/proc/meminfo");
    std::string key;
    std::string unit;
    uint64_t value = 0;
    while (file >> key >> value >> unit)
    {
        if (key == "MemAvailable:")
            return value * 1024ULL;
    }
#endif
    error = "cannot query available system RAM";
    return 0;
}
}

MemorySnapshot query_memory(std::string& error, const ncnn::VulkanDevice* device)
{
    MemorySnapshot result;
    result.ram_available = query_available_ram(error);
    if (!error.empty())
        return {};

#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc = {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
        result.process_resident = static_cast<uint64_t>(pmc.WorkingSetSize);
#elif defined(__APPLE__)
    mach_task_basic_info_data_t task = {};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&task), &count) == KERN_SUCCESS)
        result.process_resident = static_cast<uint64_t>(task.resident_size);
#elif defined(__linux__)
    uint64_t size = 0;
    uint64_t resident = 0;
    std::ifstream statm("/proc/self/statm");
    if (statm >> size >> resident)
        result.process_resident = resident * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
#endif

#if NCNN_VULKAN
    if (device)
    {
        const auto& info = device->info;
        const auto& properties = info.physicalDeviceMemoryProperties();
        uint32_t heap = 0;
        for (uint32_t i = 0; i < properties.memoryHeapCount; i++)
        {
            if ((properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                && (!(properties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                    || properties.memoryHeaps[i].size > properties.memoryHeaps[heap].size))
            {
                heap = i;
            }
        }

        result.shared_heap = true;
        for (uint32_t i = 0; i < properties.memoryTypeCount; i++)
        {
            if ((properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                && !(properties.memoryHeaps[properties.memoryTypes[i].heapIndex].flags
                    & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
            {
                result.shared_heap = false;
                break;
            }
        }

        if (!result.shared_heap)
        {
            result.host_visible_available = 0;
            for (uint32_t type = 0; type < properties.memoryTypeCount; type++)
            {
                if ((properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                    && !(properties.memoryHeaps[properties.memoryTypes[type].heapIndex].flags
                        & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
                {
                    result.host_visible_available = std::max(result.host_visible_available,
                        static_cast<uint64_t>(properties.memoryHeaps[properties.memoryTypes[type].heapIndex].size));
                }
            }
        }

        result.device_budget = properties.memoryHeaps[heap].size;
        result.vram_available = static_cast<uint64_t>(device->get_heap_budget()) * kMiB;

        if (info.support_VK_EXT_memory_budget() && ncnn::vkGetPhysicalDeviceMemoryProperties2KHR)
        {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
            budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2KHR props = {};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2_KHR;
            props.pNext = &budget;
            ncnn::vkGetPhysicalDeviceMemoryProperties2KHR(info.physicalDevice(), &props);

            uint64_t host_visible = 0;
            for (uint32_t i = 0; i < properties.memoryHeapCount; i++)
            {
                bool visible = false;
                for (uint32_t type = 0; type < properties.memoryTypeCount; type++)
                {
                    if (properties.memoryTypes[type].heapIndex == i
                        && (properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    {
                        visible = true;
                        break;
                    }
                }
                if (visible && !(properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
                {
                    const uint64_t avail = budget.heapBudget[i] > budget.heapUsage[i]
                        ? budget.heapBudget[i] - budget.heapUsage[i]
                        : 0;
                    host_visible = std::max(host_visible, avail);
                }
            }

            if (!result.shared_heap)
                result.host_visible_available = host_visible;
            result.device_usage = budget.heapUsage[heap];
            result.device_budget = budget.heapBudget[heap];
            result.vram_available = budget.heapBudget[heap] > budget.heapUsage[heap]
                ? budget.heapBudget[heap] - budget.heapUsage[heap]
                : 0;
        }
    }
#else
    (void)device;
#endif

    return result;
}

uint64_t process_peak_ram()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc = {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return static_cast<uint64_t>(pmc.PeakWorkingSetSize);
#elif defined(__linux__)
    std::ifstream file("/proc/self/status");
    std::string line;
    while (std::getline(file, line))
    {
        if (line.compare(0, 6, "VmHWM:") == 0)
        {
            uint64_t kib = 0;
            std::istringstream(line.substr(6)) >> kib;
            return kib * 1024ULL;
        }
    }
#endif
    std::string error;
    return query_memory(error, nullptr).process_resident;
}

bool check_ram_headroom(std::string& error, uint64_t budget, uint64_t bytes, const char* stage)
{
    if (budget != 0 && bytes > budget)
    {
        error = std::string(stage) + " exceeds configured RAM budget";
        return false;
    }
    return true;
}
}

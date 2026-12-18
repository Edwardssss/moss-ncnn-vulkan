cmake_minimum_required(VERSION 3.18)
project(moss-ncnn-vulkan LANGUAGES C CXX)

include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}")

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the build type" FORCE)
endif()

get_filename_component(MOSS_PROJECT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

add_executable(moss-ncnn-vulkan
    main.cpp
    pipeline.cpp
    runtime.cpp
    memory_budget.cpp
    safetensors.cpp
    tokenizer.cpp
    layout_compiler.cpp
    text_encoder.cpp
    scheduler.cpp
    transformer.cpp
    vae.cpp
    vae_tiles.cpp
    image_io.cpp
    layers/dit_fused_ops.cpp
    layers/gated_deltanet.cpp)

set(_moss_attn_shader "${CMAKE_CURRENT_SOURCE_DIR}/shader/moss_attention_cm.comp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_moss_attn_shader}")
file(READ "${_moss_attn_shader}" _moss_attn_src)
string(LENGTH "${_moss_attn_src}" _moss_attn_len)
math(EXPR _moss_c0 "${_moss_attn_len} / 3")
math(EXPR _moss_c1 "${_moss_attn_len} / 3")
math(EXPR _moss_c2 "${_moss_attn_len} - ${_moss_c0} - ${_moss_c1}")
string(SUBSTRING "${_moss_attn_src}" 0 ${_moss_c0} moss_attention_cm_p0)
string(SUBSTRING "${_moss_attn_src}" ${_moss_c0} ${_moss_c1} moss_attention_cm_p1)
math(EXPR _moss_off2 "${_moss_c0} + ${_moss_c1}")
string(SUBSTRING "${_moss_attn_src}" ${_moss_off2} ${_moss_c2} moss_attention_cm_p2)
configure_file(shader/moss_attention_shaders.h.in moss_attention_shaders.h @ONLY)

set(_moss_ffn_shader "${CMAKE_CURRENT_SOURCE_DIR}/shader/moss_ffn_cm.comp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_moss_ffn_shader}")
file(READ "${_moss_ffn_shader}" _moss_ffn_src)
string(REPLACE "#version 450\n" "#version 450\n#define H3FFN_GATE 1\n" moss_ffn_cm_gate "${_moss_ffn_src}")
configure_file(shader/moss_ffn_shaders.h.in moss_ffn_shaders.h @ONLY)

target_include_directories(moss-ncnn-vulkan PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/src/layer"
    "${CMAKE_CURRENT_BINARY_DIR}")

target_compile_features(moss-ncnn-vulkan PRIVATE cxx_std_17)

option(NCNN_DISABLE_RTTI "Build without C++ RTTI" ON)
option(NCNN_DISABLE_EXCEPTION "Build without C++ exceptions" ON)
set(moss_cxx_options "")
if(MSVC)
    if(NCNN_DISABLE_RTTI)
        list(APPEND moss_cxx_options /GR-)
    endif()
    if(NCNN_DISABLE_EXCEPTION)
        list(APPEND moss_cxx_options /EHs-c- /D_HAS_EXCEPTIONS=0)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if(NCNN_DISABLE_RTTI)
        list(APPEND moss_cxx_options -fno-rtti)
    endif()
    if(NCNN_DISABLE_EXCEPTION)
        list(APPEND moss_cxx_options -fno-exceptions)
    endif()
endif()
target_compile_options(moss-ncnn-vulkan PRIVATE ${moss_cxx_options})

include(deps_ncnn.cmake)
find_package(Threads REQUIRED)
target_link_libraries(moss-ncnn-vulkan PRIVATE ncnn Threads::Threads)

if(WIN32)
    target_link_libraries(moss-ncnn-vulkan PRIVATE psapi)
endif()

add_executable(moss_unit_tests
    tests.cpp
    runtime.cpp
    memory_budget.cpp
    safetensors.cpp
    tokenizer.cpp
    scheduler.cpp
    transformer.cpp
    vae.cpp
    vae_tiles.cpp
    image_io.cpp
    layers/dit_fused_ops.cpp
    layers/gated_deltanet.cpp)

target_include_directories(moss_unit_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/src/layer"
    "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(moss_unit_tests PRIVATE cxx_std_17)
target_compile_options(moss_unit_tests PRIVATE ${moss_cxx_options})
target_link_libraries(moss_unit_tests PRIVATE ncnn Threads::Threads)
if(WIN32)
    target_link_libraries(moss_unit_tests PRIVATE psapi)
endif()

install(TARGETS moss-ncnn-vulkan RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${MOSS_PROJECT_DIR}/README.md" "${MOSS_PROJECT_DIR}/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/moss-ncnn-vulkan)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/moss-ncnn-vulkan RENAME ncnn-LICENSE.txt OPTIONAL)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/glslang/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/moss-ncnn-vulkan RENAME glslang-LICENSE.txt OPTIONAL)

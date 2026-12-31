cmake_minimum_required(VERSION 3.16)
project(zhiyin-tsf VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ZHIYIN_CORE_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../rust/zhiyin-core/include"
    CACHE PATH "Directory containing zhiyin_core.h")
set(ZHIYIN_CORE_LIB_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../rust/target/release"
    CACHE PATH "Directory containing zhiyin_core.dll.lib / zhiyin_core.dll")

if(WIN32)
    find_library(ZHIYIN_CORE_IMPORT_LIB
        NAMES zhiyin_core.dll zhiyin_core
        HINTS "${ZHIYIN_CORE_LIB_DIR}"
        REQUIRED)

    add_library(zhiyin_tsf SHARED
        tsf_zhiyin.cpp
        zhiyin_bridge.hpp
        zhiyin_tsf.def
    )
    target_include_directories(zhiyin_tsf PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ZHIYIN_CORE_INCLUDE_DIR}"
    )
    target_link_libraries(zhiyin_tsf PRIVATE
        "${ZHIYIN_CORE_IMPORT_LIB}"
        ole32
        oleaut32
        advapi32
        user32
        gdi32
        shell32
        shlwapi
        uuid
    )
    if(MSVC)
        target_compile_options(zhiyin_tsf PRIVATE /W4 /utf-8 /EHsc)
    else()
        target_compile_options(zhiyin_tsf PRIVATE -Wall -Wextra)
    endif()

    install(TARGETS zhiyin_tsf
        RUNTIME DESTINATION bin
        LIBRARY DESTINATION bin
    )
    if(EXISTS "${ZHIYIN_CORE_LIB_DIR}/zhiyin_core.dll")
        install(FILES "${ZHIYIN_CORE_LIB_DIR}/zhiyin_core.dll"
            DESTINATION bin
        )
    endif()
else()
    message(STATUS "Non-Windows host: zhiyin_tsf.dll target skipped (zhiyin_bridge.hpp remains syntax-checkable)")
endif()

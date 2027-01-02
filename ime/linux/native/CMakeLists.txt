cmake_minimum_required(VERSION 3.16)
project(fcitx5-zhiyin VERSION 1.0.0 LANGUAGES C CXX)

# Fcitx5 5.1.x headers use std::span and std::source_location.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

include(GNUInstallDirs)

set(ZHIYIN_CORE_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../rust/zhiyin-core/include"
    CACHE PATH "Directory containing zhiyin_core.h")
set(ZHIYIN_CORE_LIB_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../rust/target/release"
    CACHE PATH "Directory containing libzhiyin_core.so")
set(ZHIYIN_RUNTIME_LIBDIR
    "/opt/zhiyin/lib"
    CACHE PATH "Runtime directory containing libzhiyin_core.so for INSTALL_RPATH")

option(BUILD_FCITX5_ADDON "Build Fcitx5 native C++ addon (zhiyin.so)" ON)
option(BUILD_IBUS_ENGINE "Build IBus native C engine (ibus-engine-zhiyin)" OFF)
option(BUILD_SMOKE_TEST "Build standalone C smoke_test harness" ON)

find_package(Threads REQUIRED)

find_library(ZHIYIN_CORE_LIBRARY
    NAMES zhiyin_core
    HINTS "${ZHIYIN_CORE_LIB_DIR}"
    REQUIRED)

if(BUILD_FCITX5_ADDON)
    find_package(Fcitx5Core REQUIRED)

    add_library(zhiyin MODULE fcitx5_zhiyin.cpp)
    set_target_properties(zhiyin PROPERTIES
        PREFIX ""
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INSTALL_RPATH "$ORIGIN/..;$ORIGIN/../../lib;${ZHIYIN_RUNTIME_LIBDIR}"
        BUILD_WITH_INSTALL_RPATH ON
    )
    target_include_directories(zhiyin PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ZHIYIN_CORE_INCLUDE_DIR}"
    )
    target_link_libraries(zhiyin PRIVATE
        Fcitx5::Core
        "${ZHIYIN_CORE_LIBRARY}"
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(zhiyin PRIVATE -Wall -Wextra -Wpedantic)

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/zhiyin-addon.conf.in"
        "${CMAKE_CURRENT_BINARY_DIR}/zhiyin-addon.conf"
        @ONLY
    )
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/zhiyin.conf.in"
        "${CMAKE_CURRENT_BINARY_DIR}/zhiyin.conf"
        @ONLY
    )

    install(TARGETS zhiyin
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/fcitx5"
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/zhiyin-addon.conf"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/fcitx5/addon"
        RENAME zhiyin.conf
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/zhiyin.conf"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/fcitx5/inputmethod"
        RENAME zhiyin.conf
    )
endif()

if(BUILD_IBUS_ENGINE)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(IBUS REQUIRED IMPORTED_TARGET ibus-1.0)

    add_executable(ibus-engine-zhiyin ibus_zhiyin.c)
    target_include_directories(ibus-engine-zhiyin PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ZHIYIN_CORE_INCLUDE_DIR}"
    )
    target_link_libraries(ibus-engine-zhiyin PRIVATE
        PkgConfig::IBUS
        "${ZHIYIN_CORE_LIBRARY}"
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(ibus-engine-zhiyin PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(ibus-engine-zhiyin PROPERTIES
        INSTALL_RPATH "$ORIGIN/../lib;${ZHIYIN_RUNTIME_LIBDIR}"
        BUILD_WITH_INSTALL_RPATH ON
    )
    install(TARGETS ibus-engine-zhiyin
        DESTINATION "${CMAKE_INSTALL_LIBEXECDIR}"
    )
endif()

if(BUILD_SMOKE_TEST)
    add_executable(zhiyin-smoke-test smoke_test.c)
    target_include_directories(zhiyin-smoke-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ZHIYIN_CORE_INCLUDE_DIR}"
    )
    target_link_libraries(zhiyin-smoke-test PRIVATE
        "${ZHIYIN_CORE_LIBRARY}"
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(zhiyin-smoke-test PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(zhiyin-smoke-test PROPERTIES
        INSTALL_RPATH "$ORIGIN/../lib;${ZHIYIN_RUNTIME_LIBDIR}"
        BUILD_WITH_INSTALL_RPATH ON
    )
    install(TARGETS zhiyin-smoke-test
        DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()

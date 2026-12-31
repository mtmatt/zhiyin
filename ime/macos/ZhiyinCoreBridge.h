/*
 * Swift Objective-C / C bridging header for Zhiyin v1.0 native macOS IME.
 *
 * Exposes the canonical C-ABI (`zy_api_version`, `zy_engine_*`, `ZyEngineConfig`,
 * `ZyRankResult`, `ZyStatus`, `ZyBackendMode`, `ZyTrimLevel`, `ZyPrecomputeKind`)
 * directly to Swift without Python or IPC.
 */

#ifndef ZHIYIN_CORE_BRIDGE_H
#define ZHIYIN_CORE_BRIDGE_H

#if defined(__has_include) && __has_include("zhiyin_core.h")
#include "zhiyin_core.h"
#else
#include "../../rust/zhiyin-core/include/zhiyin_core.h"
#endif

#endif /* ZHIYIN_CORE_BRIDGE_H */

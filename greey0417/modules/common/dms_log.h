#pragma once

// Lightweight level-gated logging for DMS pipeline.
//
// Log levels (ascending verbosity):
//   DMS_LOG_LEVEL_ERROR   0
//   DMS_LOG_LEVEL_WARN    1
//   DMS_LOG_LEVEL_INFO    2  <- default
//   DMS_LOG_LEVEL_DEBUG   3
//   DMS_LOG_LEVEL_TRACE   4
//
// Set at compile time:   -DDMS_LOG_LEVEL=3
// Set at runtime (env):  DMS_LOG_LEVEL=3 ./person_pipeline_app ...
//
// Usage:
//   DMS_LOG_INFO("[pipeline] loaded model: " << path);
//   DMS_LOG_DEBUG("[pose] inference_ms=" << ms);
//   DMS_LOG_TRACE("[person] type=" << label << " region=" << region);

#include <cstdlib>
#include <iostream>

// Numeric constants so client code can compare without string includes.
#define DMS_LOG_LEVEL_ERROR 0
#define DMS_LOG_LEVEL_WARN  1
#define DMS_LOG_LEVEL_INFO  2
#define DMS_LOG_LEVEL_DEBUG 3
#define DMS_LOG_LEVEL_TRACE 4

#ifndef DMS_LOG_LEVEL
#  define DMS_LOG_LEVEL DMS_LOG_LEVEL_INFO
#endif

namespace dms_log_detail {

inline int runtime_level() {
    static const int level = []() -> int {
        const char* env = std::getenv("DMS_LOG_LEVEL");
        if (env) {
            int v = std::atoi(env);
            if (v >= DMS_LOG_LEVEL_ERROR && v <= DMS_LOG_LEVEL_TRACE) return v;
        }
        return DMS_LOG_LEVEL;
    }();
    return level;
}

} // namespace dms_log_detail

// Each macro checks the runtime level before evaluating the message expression,
// so there is zero overhead when the level is filtered out.
#define DMS_LOG_ERROR(msg) \
    do { if (dms_log_detail::runtime_level() >= DMS_LOG_LEVEL_ERROR) \
        std::cerr << "[ERROR] " << msg << "\n"; } while (false)

#define DMS_LOG_WARN(msg) \
    do { if (dms_log_detail::runtime_level() >= DMS_LOG_LEVEL_WARN) \
        std::cerr << "[WARN]  " << msg << "\n"; } while (false)

#define DMS_LOG_INFO(msg) \
    do { if (dms_log_detail::runtime_level() >= DMS_LOG_LEVEL_INFO) \
        std::cout << "[INFO]  " << msg << "\n"; } while (false)

#define DMS_LOG_DEBUG(msg) \
    do { if (dms_log_detail::runtime_level() >= DMS_LOG_LEVEL_DEBUG) \
        std::cout << "[DEBUG] " << msg << "\n"; } while (false)

#define DMS_LOG_TRACE(msg) \
    do { if (dms_log_detail::runtime_level() >= DMS_LOG_LEVEL_TRACE) \
        std::cout << "[TRACE] " << msg << "\n"; } while (false)

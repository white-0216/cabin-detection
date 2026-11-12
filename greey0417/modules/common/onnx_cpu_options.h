#pragma once
#include <cstdlib>
#include <cstring>
#include <onnxruntime_cxx_api.h>

// Opt-in CPU tuning. Unset variables retain the original backend settings.
inline void configure_onnx_cpu(Ort::SessionOptions& options) {
    if (const char* value = std::getenv("DMS_ORT_THREADS")) {
        char* end = nullptr;
        const long threads = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && threads >= 1 && threads <= 64)
            options.SetIntraOpNumThreads(static_cast<int>(threads));
    }
    if (const char* value = std::getenv("DMS_ORT_SPIN")) {
        if (std::strcmp(value, "0") == 0 || std::strcmp(value, "1") == 0) {
            options.AddConfigEntry("session.intra_op.allow_spinning", value);
            options.AddConfigEntry("session.inter_op.allow_spinning", value);
        }
    }
}

#pragma once

#include <string>

#include "pose_depth.h"

bool loadCameraParamFromTextFile(const std::string& path,
                                 const std::string& profile,
                                 CameraParam& out,
                                 std::string* error = nullptr);

std::string cameraParamSummary(const CameraParam& cam);

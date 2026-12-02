/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <filesystem>
#include <string>

namespace physicsnemo::workflow::v1 {
class WorkflowHost;

namespace detail {
struct CliOutputPaths {
  static void validate(const WorkflowHost& host, const std::string& request,
                       const std::filesystem::path& result,
                       const std::filesystem::path& startup_report);
};
}
}

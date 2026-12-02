/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace transolver_workflow::detail {

inline constexpr char kFxDumpFile[] = "fx.f32";
inline constexpr char kEmbeddingDumpFile[] = "embedding.f32";
inline constexpr char kPermutationDumpFile[] = "permutation.i64";
inline constexpr char kSourceCellIdsDumpFile[] = "source_cell_ids.i64";

inline void validate_output_paths(
    const std::filesystem::path& standardized_output,
    const std::filesystem::path& physical_output,
    const std::filesystem::path& metadata,
    const std::filesystem::path& startup_report,
    const std::filesystem::path& dump_directory) {
  std::vector<std::pair<std::string, std::filesystem::path>> outputs{
      {"--standardized-output", standardized_output},
      {"--physical-output", physical_output},
      {"--metadata", metadata},
      {"--startup-report", startup_report},
  };
  if (!dump_directory.empty()) {
    for (const auto* name : {kFxDumpFile, kEmbeddingDumpFile,
                            kPermutationDumpFile, kSourceCellIdsDumpFile}) {
      outputs.emplace_back(std::string("--dump-input-dir/") + name, dump_directory / name);
    }
  }
  for (auto& [option, path] : outputs) {
    if (!path.empty()) {
      std::filesystem::path resolved;
      for (const auto& component : std::filesystem::absolute(path)) {
        resolved /= component;
        if (std::filesystem::is_symlink(resolved) &&
            !std::filesystem::exists(resolved)) {
          throw std::invalid_argument(
              "output path contains a dangling symlink: " + option);
        }
        resolved = std::filesystem::weakly_canonical(resolved);
      }
      path = std::move(resolved);
    }
  }
  for (std::size_t first = 0; first < outputs.size(); ++first) {
    if (outputs[first].second.empty()) {
      continue;
    }
    for (std::size_t second = first + 1; second < outputs.size(); ++second) {
      if (outputs[second].second.empty()) {
        continue;
      }
      std::error_code error;
      if (outputs[first].second == outputs[second].second ||
          std::filesystem::equivalent(
              outputs[first].second, outputs[second].second, error)) {
        throw std::invalid_argument(
            "output paths must be distinct: " + outputs[first].first +
            " and " + outputs[second].first);
      }
    }
  }
}

}  // namespace transolver_workflow::detail

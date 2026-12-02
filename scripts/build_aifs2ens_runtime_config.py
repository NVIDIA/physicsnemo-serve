# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the AIFS2ENS deployment configuration from the shared role settings."""

import argparse
import json
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared_config", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    config = json.loads(args.shared_config.read_text())
    manifest = yaml.safe_load(args.manifest.read_text())
    timeouts = manifest["runtime"]["hook_timeout_seconds"]
    for role in ("prepare", "postprocess"):
        timeout = timeouts[role]
        if type(timeout) is not int or timeout <= 0:
            raise ValueError(f"{role} hook timeout must be a positive integer")
        config["roles"][role]["config"]["hook_timeout_secs"] = timeout

    args.output.write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()

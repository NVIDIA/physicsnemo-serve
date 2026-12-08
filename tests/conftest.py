# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.fixture
def mock_qa_runner_git_blob(monkeypatch):
    """Supply runner blobs for controller tests using synthetic source SHAs."""
    from scripts import prepare_pnms_qa_context

    def read_blob(repository, command, kind, object_name):
        assert (command, kind) == ("cat-file", "blob")
        _, relative = object_name.split(":", 1)
        return (repository / relative).read_bytes()

    monkeypatch.setattr(prepare_pnms_qa_context, "_git", read_blob)

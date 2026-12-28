# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "stage_native.py"


@pytest.mark.parametrize("failure", [None, "missing", "permissions", "existing"])
def test_stage_native(tmp_path, failure):
    source, target = tmp_path / "build", tmp_path / "package"
    (source / "bin").mkdir(parents=True)
    target.mkdir()
    (target / "__init__.py").touch()
    suffix = (
        ".abi3.so"
        if sys.version_info >= (3, 12)
        else sysconfig.get_config_var("EXT_SUFFIX")
    )
    for name in ("_host", "_native"):
        (source / f"{name}{suffix}").write_text(name)
    launcher = source / "bin/ts-host"
    if failure != "missing":
        launcher.write_text("launcher")
        launcher.chmod(0o644 if failure == "permissions" else 0o755)
    if failure == "existing":
        (target / f"_host{suffix}").write_text("previous")
    result = subprocess.run(
        [sys.executable, SCRIPT, source, target], capture_output=True, text=True
    )
    if failure:
        assert result.returncode != 0
        assert not (target / f"_native{suffix}").exists()
        if failure == "existing":
            assert (target / f"_host{suffix}").read_text() == "previous"
        return
    assert result.returncode == 0, result.stderr
    for name in ("_host", "_native"):
        assert (target / f"{name}{suffix}").read_text() == name
    assert os.access(target / "bin/ts-host", os.X_OK)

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

"""Stage a matched, prebuilt engine into a fresh editable source tree."""

import argparse
import os
import shutil
import sys
import sysconfig
from pathlib import Path


def stage_native(source: Path, target: Path) -> None:
    """Copy both Python extensions and their rank launcher from one build."""
    if not (target / "__init__.py").is_file():
        raise ValueError(f"Expected a tokenspeed_engine source package at {target}")
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("tokenspeed-engine requires a standard GIL-enabled CPython")
    suffix = (
        ".abi3.so"
        if sys.version_info >= (3, 12)
        else sysconfig.get_config_var("EXT_SUFFIX")
    )
    launcher = Path("bin/ts-host")
    artifacts = (Path(f"_native{suffix}"), Path(f"_host{suffix}"), launcher)
    for name in artifacts:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing engine artifact {path}")
        if name == launcher and not os.access(path, os.X_OK):
            raise PermissionError(f"Rank launcher is not executable: {path}")
        if os.path.lexists(target / name):
            raise FileExistsError(f"Refusing to overwrite {target / name}")

    (target / "bin").mkdir(exist_ok=True)
    for name in artifacts:
        shutil.copy2(source / name, target / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Built tokenspeed_engine package")
    parser.add_argument("target", type=Path, help="Fresh tokenspeed_engine package")
    args = parser.parse_args()
    stage_native(args.source, args.target)

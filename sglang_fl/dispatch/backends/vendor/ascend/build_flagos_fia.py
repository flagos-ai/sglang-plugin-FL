# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build the CANN FIA library against an installed CANN SDK."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cann-home",
        type=Path,
        default=Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann")),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("libsglang_fl_ascend_fia.so"),
    )
    args = parser.parse_args()
    source = Path(__file__).with_name("flagos_fia.cc")
    include = args.cann_home / "include"
    library = args.cann_home / "lib64"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{include}",
            str(source),
            f"-L{library}",
            "-lopapi",
            "-lascendcl",
            "-o",
            str(args.output),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

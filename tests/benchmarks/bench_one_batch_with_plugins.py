"""Run SGLang bench_one_batch after loading installed SGLang plugins."""

import runpy

from sglang.srt.plugins import load_plugins
from tests.benchmarks.utils import benchmark_module


def main() -> None:
    load_plugins()
    runpy.run_module(benchmark_module("one_batch"), run_name="__main__")


if __name__ == "__main__":
    main()

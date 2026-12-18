"""Run the unchanged two-engine example with a parent-owned resource tracker."""

import multiprocessing
import runpy
import sys


def run_example(path):
    sys.argv = [path]
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    # Engine.shutdown kills all descendants on 1.0. A spawned child shares
    # its parent's tracker, so the baseline can reuse it after MTP shutdown.
    child = multiprocessing.get_context("spawn").Process(
        target=run_example, args=(sys.argv[1],)
    )
    child.start()
    child.join()
    sys.exit(child.exitcode)

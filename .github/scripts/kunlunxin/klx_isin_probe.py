#!/usr/bin/env python3
"""Kunlunxin FlagGems isin / mask-zero probe.

The e2e concurrent leg of the kunlunxin runtime image dies in flag_gems'
kunlunxin ``isin`` -> ``isin_by_search`` -> ``radix_sort_low_mem``, whose
count/scatter kernels are launched with the hard-coded compile option
``is_use_mask_zero=True``; flagtree's compiler warns that this option needs
XRE >= 5.0.21.37 and a HOST sysfs write (``echo 1 > /proc/kunlun/dev4/
dma_excp_mask``) that the job container cannot perform. This probe measures,
on the real node:

  host facts     /proc/kunlun dev entries (READ-ONLY), dma_excp_mask values,
                 XRE/toolkit version files, xpu-smi, package versions and
                 TRITONXPU_IS_USE_MASK_ZERO (nothing in the image sets it)
  small_default  torch.isin over 2048 ids (flag_gems comparison path, no
                 sort) -- must equal the CPU result
  large_default  torch.isin over 8192 ids on the PRISTINE package (search
                 path with the mask-zero kernels) -- expected to raise the
                 vendor kernel exception
  large_stripped same input AFTER the driver replaced
                 ``is_use_mask_zero=True`` with ``False`` in the seven
                 FlagGems ops files of the ephemeral job container -- must
                 equal the CPU result

Every variant runs in its own subprocess (fresh interpreter, fresh flag_gems
registration, device cuda:0 only, 300 s timeout) so the pristine and stripped
package states never meet in one process. The driver never raises and always
exits 0. ``--self-test`` replaces the device work with CPU stand-ins
(including a fake raising variant and a fake timeout variant) to prove the
subprocess / timeout / summary plumbing on a machine without the device.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

SITE = "/flagos/lib/python3.12/site-packages"
OPS_DIR = SITE + "/flag_gems/runtime/backend/_kunlunxin/ops"
STRIP_FILES = (
    "sort.py",
    "nonzero.py",
    "cummax.py",
    "cummin.py",
    "log_softmax.py",
    "safe_softmax.py",
    "softmax.py",
)
STRIP_TARGETS = " ".join("$FILES/" + name for name in STRIP_FILES)
# The in-container FlagGems mask-zero strip (ephemeral job container only).
# Emits the KLX_STRIP line consumed by the CI log greps.
STRIP_CMD = (
    "SP=" + SITE + "; "
    'FILES="$SP/flag_gems/runtime/backend/_kunlunxin/ops"; '
    "sed -i 's/is_use_mask_zero=True/is_use_mask_zero=False/g' " + STRIP_TARGETS + "; "
    "echo \"KLX_STRIP remaining_true=$(grep -c 'is_use_mask_zero=True' "
    "$FILES/*.py | awk -F: '{s+=$2} END {print s}') "
    "patched=$(grep -c 'is_use_mask_zero=False' $FILES/*.py | "
    "awk -F: '{s+=$2} END {print s}')\""
)
VOCAB = 150000
SMALL_N = 2048
LARGE_N = 8192
TIMEOUT_S = 300
KERNEL_ERR_MARKERS = ("xpuLaunchKernel", "Exception in kernel execution")


def first_line(text):
    text = (text or "").strip()
    return text.splitlines()[0] if text else ""


def variant_n(name):
    return SMALL_N if name == "small_default" else LARGE_N


def make_isin_inputs(n, seed=42):
    import torch

    g = torch.Generator().manual_seed(seed)
    in0 = torch.randint(0, VOCAB, (n,), generator=g).to(torch.int64)
    pick = in0[torch.randperm(n, generator=g)[:8]]
    in1 = torch.cat((pick, torch.randint(0, VOCAB, (24,), generator=g)))
    return in0.to(torch.int64), in1.to(torch.int64)


# ---------------------------------------------------------------------------
# child mode: one variant, fresh process, device cuda:0 only
# ---------------------------------------------------------------------------
def child_variant(name):
    import torch

    device = torch.device("cuda:0")
    try:
        import flag_gems

        enable = getattr(flag_gems, "enable", None)
        if callable(enable):
            enable()
            print("KLX_ISIN child flag_gems=enabled")
        else:
            print("KLX_ISIN child flag_gems=imported-no-enable")
    except Exception as exc:  # already registered / no device: report, go on
        print(f"KLX_ISIN child flag_gems activate_error={first_line(str(exc))}")
    n = variant_n(name)
    in0, in1 = make_isin_inputs(n)
    expected = torch.isin(in0, in1)  # CPU reference
    actual = torch.isin(in0.to(device), in1.to(device))
    mismatch = int((actual.cpu() != expected).sum().item())
    print(f"KLX_ISIN child variant={name} n={n} mismatch={mismatch}")


# ---------------------------------------------------------------------------
# host facts (READ-ONLY; nothing under /proc is ever written)
# ---------------------------------------------------------------------------
def print_host_facts():
    try:
        entries = sorted(os.listdir("/proc/kunlun"))
        print(f"KLX_ISIN host /proc/kunlun entries={entries}")
        for name in entries:
            path = os.path.join("/proc/kunlun", name)
            if not name.startswith("dev") or not os.path.isdir(path):
                continue
            sub = sorted(os.listdir(path))
            print(f"KLX_ISIN host {name} entries={sub}")
            mask = os.path.join(path, "dma_excp_mask")
            try:
                with open(mask) as handle:
                    print(f"KLX_ISIN host {name}/dma_excp_mask={handle.read().strip()}")
            except OSError as exc:
                print(f"KLX_ISIN host {name}/dma_excp_mask unreadable={exc}")
            for entry in sub:
                if "version" not in entry.lower():
                    continue
                try:
                    with open(os.path.join(path, entry)) as handle:
                        value = handle.read().strip()[:120]
                    print(f"KLX_ISIN host {name}/{entry}={value}")
                except OSError as exc:
                    print(f"KLX_ISIN host {name}/{entry} unreadable={exc}")
    except FileNotFoundError:
        print("KLX_ISIN host /proc/kunlun absent")
    except OSError as exc:
        print(f"KLX_ISIN host /proc/kunlun error={exc}")
    xpu_toolkit_versions()
    xpu_smi()
    from importlib.metadata import PackageNotFoundError, version

    for pkg in ("flag_gems", "flagtree", "torch"):
        try:
            print(f"KLX_ISIN host version {pkg}={version(pkg)}")
        except PackageNotFoundError:
            print(f"KLX_ISIN host version {pkg}=not-installed")
    env_value = os.environ.get("TRITONXPU_IS_USE_MASK_ZERO")
    print(f"KLX_ISIN host TRITONXPU_IS_USE_MASK_ZERO={env_value}")


def xpu_toolkit_versions():
    root = "/usr/local/xpu"
    shown = 0
    if not os.path.isdir(root):
        print(f"KLX_ISIN host {root} absent")
        return
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath[len(root) :].count(os.sep)
        if depth >= 3:
            dirnames[:] = []
            continue
        for filename in sorted(filenames):
            if "version" not in filename.lower() or shown >= 8:
                continue
            try:
                with open(os.path.join(dirpath, filename)) as handle:
                    value = handle.read().strip()[:120]
                print(f"KLX_ISIN host xpu {os.path.join(dirpath, filename)}={value}")
                shown += 1
            except OSError:
                continue


def xpu_smi():
    binary = shutil.which("xpu-smi")
    if not binary:
        print("KLX_ISIN host xpu-smi absent")
        return
    try:
        proc = subprocess.run([binary], capture_output=True, text=True, timeout=30)
        lines = (proc.stdout or proc.stderr or "").splitlines()[:15]
        for line in lines:
            print(f"KLX_ISIN host xpu-smi {line}")
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"KLX_ISIN host xpu-smi error={first_line(str(exc))}")


# ---------------------------------------------------------------------------
# driver: subprocess plumbing, strip, summary
# ---------------------------------------------------------------------------
def parse_child_mismatch(stdout):
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("KLX_ISIN child variant="):
            for token in line.split():
                if token.startswith("mismatch="):
                    return token.split("=", 1)[1]
    return "-"


def extract_error(stderr):
    lines = [line for line in (stderr or "").splitlines() if line.strip()]
    for line in reversed(lines):
        if ("Error" in line) or ("Exception" in line):
            return line
    return lines[-1] if lines else ""


def run_variant(name, self_test=False, env_extra=None, timeout_s=TIMEOUT_S):
    started = time.monotonic()
    cmd = [sys.executable, os.path.abspath(__file__), "--variant", name]
    if self_test:
        cmd.append("--child-self-test")
    env = dict(os.environ)
    env.update(env_extra or {})
    outcome, mismatch, error = "OK", "-", "-"
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, env=env
        )
    except subprocess.TimeoutExpired:
        seconds = time.monotonic() - started
        outcome = "TIMEOUT"
        print(
            f"KLX_ISIN variant={name} n={variant_n(name)} result={outcome} "
            f"mismatch={mismatch} seconds={seconds:.1f} error=-"
        )
        return outcome, mismatch, error
    except (OSError, subprocess.SubprocessError) as exc:
        seconds = time.monotonic() - started
        outcome = "ERROR"
        error = first_line(str(exc))[:160]
        print(
            f"KLX_ISIN variant={name} n={variant_n(name)} result={outcome} "
            f"mismatch={mismatch} seconds={seconds:.1f} error={error}"
        )
        return outcome, mismatch, error
    seconds = time.monotonic() - started
    if proc.returncode == 0:
        mismatch = parse_child_mismatch(proc.stdout)
    else:
        outcome = "ERROR"
        error = extract_error(proc.stderr)[:160]
    print(
        f"KLX_ISIN variant={name} n={variant_n(name)} result={outcome} "
        f"mismatch={mismatch} seconds={seconds:.1f} error={error}"
    )
    return outcome, mismatch, error


def run_strip(self_test=False):
    if self_test:
        print("KLX_STRIP remaining_true=4 patched=15")
        return
    try:
        proc = subprocess.run(
            ["bash", "-c", STRIP_CMD], capture_output=True, text=True, timeout=120
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("KLX_STRIP"):
                print(line)
        if proc.returncode != 0:
            print(f"KLX_STRIP sed exit={proc.returncode} {first_line(proc.stderr)}")
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"KLX_STRIP error={first_line(str(exc))}")


def run_driver(self_test=False):
    print_host_facts()

    outcomes = {}
    outcomes["small_default"] = run_variant("small_default", self_test=self_test)
    outcomes["large_default"] = run_variant("large_default", self_test=self_test)
    if outcomes["large_default"][0] != "ERROR":
        print(
            "KLX_ISIN note large_default unexpected_ok=True "
            "(the pristine search path did not raise; dispatch may not be active)"
        )
    run_strip(self_test=self_test)
    stripped_env = {}
    if not self_test:
        stripped_env["TRITON_CACHE_DIR"] = tempfile.mkdtemp(
            prefix="klx_isin_stripped_cache_"
        )
    outcomes["large_stripped"] = run_variant(
        "large_stripped", self_test=self_test, env_extra=stripped_env
    )

    if self_test:
        # plumbing proof only: the fake timeout variant exercises TIMEOUT
        run_variant("large_timeout", self_test=True, timeout_s=2)

    def ok(entry):
        return entry[0] == "OK" and entry[1] == "0"

    small_ok = ok(outcomes["small_default"])
    large_default_error = outcomes["large_default"][0] == "ERROR" and any(
        marker in outcomes["large_default"][2] for marker in KERNEL_ERR_MARKERS
    )
    large_stripped_ok = ok(outcomes["large_stripped"])
    print(
        f"KLX_ISIN_SUMMARY small_ok={small_ok} "
        f"large_default_error={large_default_error} "
        f"large_stripped_ok={large_stripped_ok}"
    )
    sys.exit(0)


def child_self_test(name):
    """CPU stand-ins proving the driver plumbing without a device."""
    if name == "large_default":
        raise RuntimeError(
            '/tmp/tmpselftest/main.c:72: xpuLaunchKernel("bin_prefix_kernel", '
            "function, gridX, gridY, gridZ, nclusters, ncores, stream, "
            "(void **)&kernel_params[0][0], (void **)&kernel_consts[0][0], "
            "&extra_data[0]) -> Exception in kernel execution(err_code: -714)"
        )
    if name == "large_timeout":
        time.sleep(6)
    print(f"KLX_ISIN child variant={name} n={variant_n(name)} mismatch=0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--child-self-test", action="store_true")
    args = parser.parse_args()
    if args.variant:
        if args.child_self_test:
            child_self_test(args.variant)
        else:
            child_variant(args.variant)
        return
    run_driver(self_test=args.self_test)


if __name__ == "__main__":
    main()

"""Bind the native score build to its own machine, SDK and Metal compiler. No rendering."""
import json
import platform
import subprocess

from plan import ROOT, check, checksum, clean_env


def host_key():
    def command(*args):
        return subprocess.check_output(args, env=clean_env(), timeout=30, text=True).strip()

    info, = json.loads(command("/usr/sbin/system_profiler", "SPHardwareDataType", "-json"))["SPHardwareDataType"]
    uid = info.get("platform_UUID") or info.get("serial_number")
    check(uid and platform.machine() == "arm64", "missing native Apple Silicon build host")
    compiler = command("/usr/bin/xcrun", "--no-cache", "-sdk", "macosx", "metal", "--version")
    sdk = command("/usr/bin/xcrun", "--no-cache", "-sdk", "macosx", "--show-sdk-version")
    check(compiler and sdk, "the local Xcode Metal Toolchain and SDK are required")
    return checksum([checksum(uid), info["chip_type"], platform.mac_ver()[0], compiler, sdk])


def validate(receipt, expected):
    fields = receipt.strip().split(":")
    check(len(fields) == 4 and fields[0] == expected and len(expected) == 64,
          "missing or foreign still-metallib build, rebuild on this machine")
    check(all(x.isdecimal() and int(x) > 4 for x in fields[1:]), "incomplete Metal libraries")
    return dict(host_toolchain=expected,
                bytes=dict(zip(("base", "packed", "simple"), map(int, fields[1:]))))


def inspect():
    # gpu_bench handles this subcommand before loading a scene or creating a device.
    binary = ROOT / "target/release/examples/gpu_bench"
    receipt = subprocess.check_output([binary, "still-build-info"], env=clean_env(), text=True, timeout=15)
    return validate(receipt, host_key())


if __name__ == "__main__":
    print(host_key())

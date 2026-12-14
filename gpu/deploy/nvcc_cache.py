#!/usr/bin/env python3
"""Deterministic content-addressed nvcc -c object cache (NVCC_CACHE_DIR).

Keys every `-c <src> -o <out.o>` compile by SHA-256 of:
  (real nvcc --version, normalized compile flags, preprocessed bytes via nvcc -E).
Passes all link, dlink, cubin, ptx, preprocess, and version calls straight through.
Credit: Deepak Buddha.
"""
import hashlib
import os
import shutil
import subprocess
import sys

REAL_NVCC = os.path.join(os.environ.get("CUDA_PATH", "/usr/local/cuda"), "bin", "nvcc")
CACHE_DIR = os.environ.get("NVCC_CACHE_DIR") or os.path.expanduser("~/.cache/nvcc_o")
args = sys.argv[1:]

is_c = "-c" in args
skip_flags = (
    "-E", "-M", "-MM", "--preprocess", "-cubin", "--cubin",
    "-ptx", "--ptx", "-dlink", "--device-link", "--version", "-V",
)
skip = any(a in skip_flags for a in args)

out_path = None
src_path = None
if is_c and not skip:
    i = 0
    while i < len(args):
        if args[i] == "-o" and i + 1 < len(args):
            out_path = args[i + 1]
            i += 2
            continue
        if args[i] == "-c" and i + 1 < len(args) and not args[i + 1].startswith("-"):
            src_path = args[i + 1]
        i += 1
    if src_path is None:
        for a in reversed(args):
            if a.endswith((".cu", ".c", ".cc", ".cpp")) and os.path.isfile(a):
                src_path = a
                break

if not (
    is_c and not skip and out_path and src_path
    and out_path.endswith(".o") and os.path.isfile(src_path)
):
    os.execv(REAL_NVCC, [REAL_NVCC] + args)

os.makedirs(CACHE_DIR, exist_ok=True)
pre_args = [REAL_NVCC, "-E"]
key_flags = []
i = 0
while i < len(args):
    a = args[i]
    if a == "-o":
        i += 2
        continue
    if a == "-c":
        i += 1
        continue
    pre_args.append(a)
    if a != src_path:
        if a.startswith("--pre-include="):
            key_flags.append("--pre-include=" + os.path.basename(a.split("=", 1)[1]))
        else:
            key_flags.append(a)
    i += 1

pre = subprocess.run(pre_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
if pre.returncode != 0:
    os.execv(REAL_NVCC, [REAL_NVCC] + args)

# Strip path line markers so identical sources in lane dirs share hits.
norm_lines = [
    ln for ln in pre.stdout.splitlines(True)
    if not ln.startswith(b"# ") and not ln.startswith(b"#line ")
]
ver = subprocess.run(
    [REAL_NVCC, "--version"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
).stdout

h = hashlib.sha256()
h.update(ver)
# Include source basename: nvcc embeds it in __cudaRegisterLinkedBinary_<name>.
h.update(b"SRC\0" + os.path.basename(src_path).encode() + b"\0")
h.update(b"\0".join(f.encode() for f in key_flags))
h.update(b"\0PRE\0")
for ln in norm_lines:
    h.update(ln)
cached = os.path.join(CACHE_DIR, h.hexdigest() + ".o")

if os.path.isfile(cached):
    tmp = out_path + f".tmp.{os.getpid()}"
    shutil.copyfile(cached, tmp)
    os.replace(tmp, out_path)
    sys.exit(0)

res = subprocess.run([REAL_NVCC] + args)
if res.returncode == 0 and os.path.isfile(out_path):
    tmp = cached + f".tmp.{os.getpid()}"
    try:
        shutil.copyfile(out_path, tmp)
        os.replace(tmp, cached)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
sys.exit(res.returncode)

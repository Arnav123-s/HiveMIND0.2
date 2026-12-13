# HiveMIND on a laptop

Extract the whole private ZIP to a writable local folder. Open a terminal in
`HiveMIND`. Use 64-bit Python 3.12 or 3.13. Only the initial setup downloads
packages. It checks the archive manifest and the original P3b hashes, installs
CPU PyTorch in `.venv-laptop`, runs native checks and opens the requested mode.
Run on the owner's machine only after approval.

## Windows x86-64

Use PowerShell and Python from python.org. The release ZIP includes the x64
DLLs and executable. Setup installs the Visual C++ runtime for PyTorch inside
the private environment. A source checkout needs Visual Studio 2022 with Desktop
development with C++ and a recent Windows SDK, or a MinGW-w64 toolchain.
For MinGW, set `$env:CMAKE_GENERATOR = 'MinGW Makefiles'` in that toolchain's shell.

```powershell
.\setup_windows.ps1 chat
```

If PowerShell script execution is restricted, the same setup is available with
`py -3.12 .\bench\cpu\setup_laptop.py chat`. To run again offline use
`.\.venv-laptop\Scripts\python.exe hivemind_standalone.py chat`.

## Linux or macOS

Use a recent GCC or Clang with C++17, Make and Python with venv. On Debian
or Ubuntu install `build-essential` and `python3-venv`. On macOS use Apple
silicon, macOS 14 or newer, native arm64 Python and the Xcode Command Line
Tools. The pinned PyTorch release has no Intel Mac wheel. Apple Clang and
MSVC run native loops serially when compatible OpenMP support is absent.

```sh
sh setup_unix.sh chat
```

To run again offline use `.venv-laptop/bin/python hivemind_standalone.py chat`.
Set the environment variable `PYTHON` to the desired Python executable before
setup if the system default is another version.

## Commands after setup

These examples use `python` from the private environment. Activate it with
`. .venv-laptop/bin/activate` on Unix or `.\.venv-laptop\Scripts\Activate.ps1`
on Windows, or use the direct interpreter paths above.

```sh
python hivemind_standalone.py chat
python hivemind_standalone.py chat --prompt "The next" --bytes 40
python hivemind_standalone.py bench
python hivemind_standalone.py adapt README.md --offset 4096
python hivemind_standalone.py deep-adapt README.md --offset 4096
python hivemind_standalone.py chat --deep-adapt
python hivemind_standalone.py bench --deep-adapt
python hivemind_standalone.py qualify
python bench/cpu/sr3-laptop.py p3b --check
```

- Chat greedily continues UTF-8 input with a 512-byte context. Use `/quit`,
  EOF or Ctrl-C to exit. Context lasts for the interactive session. Only
  the two explicit learning commands update weights.
- Each learning command reads one 1,025-byte window and runs eight updates.
  Replace the example file and offset with your own data. The offset selects
  the input window. Every run resumes the durable model, including when
  using the same window again. Ctrl-C during learning finishes and saves
  that window before exiting with status 130.
- Keep `.laptop-state` private. It contains replay data. Default HEAD and
  `.laptop-state/.deep-adapt/HEAD` are independent. Use `--store DIR` to
  choose another local NTFS or POSIX directory. Allow several GB for deep
  snapshots. Avoid shared folders and cloud sync during training.
- To roll back the default model run
  `python bench/cpu/standalone.py p3b .laptop-state --rollback P3b`.
  Append `--deep-adapt` for the separate deep model. A saved digest can
  replace `P3b` to select a retained version. In the default store, rollback
  publishes a new HEAD with the restored version in `restored_from`.
- `bench` times one 512-byte prefill and checks 64 cached steps. The banner
  shows the native ISA and chosen thread counts. Use `--threads 1` to fix
  the inference and learning teams or leave the existing tuner enabled.
  `--ram-cap-bytes N` lowers the 2 GB resident limit (2.5 GB for deep
  learning). Linux also limits address space to 9.5 GB by default,
  Windows limits private commit using a Job Object, and macOS checks RSS
  at worker and trainer boundaries. The macOS checks cannot prevent
  transient peaks. Native admission checks apply on all platforms.
- `qualify` runs the same ten fresh local processes as S-R3 `--check`.
  It creates a new `sr3-*` receipt folder and uses a disposable store.
  The original sensor-based Linux acceptance procedure requires the full
  repository, local historical revisions and temperature counters.
- The archive includes only the seven required P3b files. The archived
  `p3b_run.py` is verified as data and never imported. For a repository
  checkout place those files in `p3b/` or export `P3B` before building.
  The native executable embeds the inference weights. Keep it private too.
  Keep that directory separate from stores. No runtime command needs Git,
  a network connection or a GPU.

## Build and verify a release

From the full repository, with the requirements in `bench/cpu/STANDALONE.md`
and `P3B` pointing to the private export, run the Linux checks below.
Use fresh paths for the detached worktree and the archive.

```sh
base=1bca26003236f63ccf8411d524a5e33e3173386c
git worktree add --detach ../w13e "$base"
make -C ../w13e/bench/cpu -j4 standalone
make -C bench/cpu -j4 standalone
python bench/cpu/verify_laptop_parity.py "$P3B" parity.json --reference ../w13e --baseline "$base" --threads 2
python -m pytest -q bench/cpu tests/test_store_io.py
cmake -S bench/cpu -B ../win64 -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=AMD64 -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++-posix -DCMAKE_BUILD_TYPE=Release
cmake --build ../win64 --parallel 4
python bench/cpu/package_laptop.py "$P3B" ../HiveMIND-laptop.zip --windows ../win64
```

The parity harness checks 32 ordered groups of eight P3b blocks, learning
losses, the learned state in W13 format and exact FP32 recovery after fresh
restarts. The new HEAD also authenticates publication metadata. Linux keeps
the original scalar math library calls. On Windows and macOS a compatibility
layer preserves the reference FP32 rounding points for rotary angles,
softmax and GELU. Training still uses the original PyTorch and native update
operations. Differences between runtime libraries can affect learned
checkpoints across hosts. Keep an active store on one computer.

Use the POSIX-threaded MinGW-w64 compiler for the optional Windows build.
Omitting `--windows ../win64` produces a source-only native build that requires
a local C++ compiler on Windows too. Both archives contain the private export.
Never commit them, receipt directories or local checkpoints.

# HIPIFY has moved!

This project is now located in the
[AMD Fork of the LLVM Project](https://github.com/ROCm/llvm-project), under the
"amd/hipify" directory. This repository is now read-only.

All issues and pull requests related to the ROCm hipify should be filed at
https://github.com/ROCm/llvm-project with the `hipify` tag.

Users wishing to include hipify with upstream LLVM without needing to clone the
entire ROCm llvm-project fork can still do so as follows:

    cd <upstream-llvm-project>
    git remote add rocm-llvm https://github.com/ROCm/llvm-project.git
    git fetch rocm-llvm <branch> (default branch is amd-staging)
    git checkout rocm-llvm/<branch> -- amd (default branch is amd-staging)

The amd-specific projects, including comgr, hipcc, device-libs, and hipify, will
now be present in the `<upstream llvm-project>/amd` directory.

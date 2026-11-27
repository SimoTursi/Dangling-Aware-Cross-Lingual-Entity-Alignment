#!/bin/bash
#SBATCH --job-name=rizzo_build
#SBATCH --partition=sapphire
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/out/rizzo_build_%j.out
#SBATCH --error=logs/err/rizzo_build_%j.err

# Build llama.cpp for Rizzo Flow (the LLM server of Stage 5, thesis Section 5.5.2) on Spartan.
# Why: the prebuilt runtime that `rizzo download` fetches does not run on Spartan:
# it needs GLIBC 2.38 (Spartan: 2.34) and CUDA 13 (L40S driver
# 570.211.01 supports up to CUDA 12.8). So we compile the SAME commit Rizzo pins
# (161755f, release b11081: its ctypes bindings are tied to that header) with the
# cluster's CUDA 12.8 and GCC 13.3, in the same layout as the release build
# (shared libs, backends as plug-ins loaded by ggml_backend_load_all_from_path).
# nvcc needs no GPU, so this runs on a CPU node.
# GPU archs: 80 = A100, 89 = L40S, 90 = H100.
# Result: ~/rizzo-flow/runtimes/llama-161755f-cuda128, to use with
#   export RIZZO_LLAMA_DIR=$HOME/rizzo-flow/runtimes/llama-161755f-cuda128

set -euo pipefail
COMMIT=161755f29e415e2c33efe906e91843c068efd664
SRC=$HOME/rizzo-flow/runtimes/src/llama.cpp
OUT=$HOME/rizzo-flow/runtimes/llama-161755f-cuda128

module purge
module load GCCcore/13.3.0 GCC/13.3.0 CMake/3.31.8 CUDA/12.8.0
gcc --version | head -1; nvcc --version | tail -2; cmake --version | head -1

mkdir -p "$SRC"
cd "$SRC"
if [ ! -d .git ]; then
    git init -q
    git remote add origin https://github.com/ggml-org/llama.cpp
fi
git fetch -q --depth 1 origin "$COMMIT"
git checkout -q FETCH_HEAD
echo "source at $(git rev-parse HEAD)"

cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80;89;90" \
    -DGGML_BACKEND_DL=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_CPU_ALL_VARIANTS=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF
# The last target, the `llama` command-line app, fails to link because the server/examples are
# switched off (cannot find -lllama-server-impl / -lllama-cli-impl).
# We only need the libraries, so keep going past it and check the libraries explicitly.
cmake --build build -j "$SLURM_CPUS_PER_TASK" -- -k || echo "build finished with errors (expected: llama-app)"
for lib in libllama.so libggml.so libggml-base.so libggml-cuda.so; do
    test -e "build/bin/$lib" || { echo "MISSING $lib"; exit 1; }
done

mkdir -p "$OUT"
cp -a build/bin/*.so* "$OUT"/
echo "=== installed in $OUT"
ls "$OUT"
# Sources and build tree are no longer needed (home quota).
rm -rf "$SRC/build"

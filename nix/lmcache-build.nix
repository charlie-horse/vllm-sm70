# LMCache 0.5.9 built from the PyPI sdist for sm_70 (CUDA 12.6) against the
# same torch as vLLM's tree. The PyPI wheels are a CUDA 13 build (archs 7.5+),
# so they can't run on sm_70 (docs/pins.md, LMCache).
# Output layout (put it on PYTHONPATH after `tree` and `sm70ext`):
#   $out/lmcache/                    the package, incl. cuda_ops, lmcache_native,
#                                    lmcache_redis and lmcache_fs (*.so)
#   $out/lmcache-0.5.9.dist-info/    METADATA (version 0.5.9, which vLLM reads)
#                                    and entry_points.txt (`lmcache` & co.)
# Patches: ./patches/lmcache (list in default.nix), applied with --fuzz=0.
# Runtime deps not in vLLM's set are the `lmcache` group in ./pyenv. Five
# locked versions are above LMCache's declared caps (numpy, protobuf,
# opentelemetry-api, prometheus_client, opentelemetry-exporter-prometheus;
# docs/pins.md); none is an import problem on our paths, and no runtime-deps
# check runs (lmcache is not a resolved lock entry; vLLM reads only the version).

# The gRPC stubs (`lmcache server` imports them) come from LMCache's own
# _generate.py, run with nixpkgs' grpcio-tools: the sdist pins grpcio-tools
# 1.78, which needs protobuf<7. The generated code must not be newer than the
# runtime's protobuf and grpcio.
# Not built:
# - rust/raw_block (a separate maturin package; only the raw-block L2 adapter
#   uses it, and it fails lazily).
# - NIXL / Mooncake / Aerospike / HF3FS: their headers and libs are not inputs.
{
  pkgs,
  lib,
  cuda,
  buildVenv,
  site,
}:
let
  version = "0.5.9";

  sdist = pkgs.fetchurl {
    url = "https://files.pythonhosted.org/packages/7d/6a/41e830eb812ff7c7961c8bd4d446aa9fa0c1a988630f6380b793ffe05f81/lmcache-${version}.tar.gz";
    sha256 = "226a729050a9163575af938a7bdd1feca174e3f4f5dfac2b3b3ba7925a71000b";
  };

  grpcTools = pkgs.python3.withPackages (ps: [ ps.grpcio-tools ]);

  src = pkgs.applyPatches {
    name = "lmcache-${version}-sm70-source";
    src = sdist;
    patches = import ./patches/lmcache;
    patchFlags = [
      "-p1"
      "--fuzz=0"
      "--no-backup-if-mismatch"
    ];
  };
in
cuda.backendStdenv.mkDerivation {
  pname = "lmcache-sm70";
  inherit version src;

  nativeBuildInputs = [ cuda.cudatoolkit ];
  dontConfigure = true;
  dontStrip = true;
  dontPatchELF = true;

  env = {
    # Pick the CUDA profile outright (else ascend/maca are probed first).
    BUILD_WITH_CUDA = "1";
    TORCH_CUDA_ARCH_LIST = "7.0";
    # Only selects requirements/cuda12_core.txt; no effect on compiled code.
    LMCACHE_CUDA_MAJOR = "12";
    # No .git in the sdist.
    SETUPTOOLS_SCM_PRETEND_VERSION = version;
    NVCC_THREADS = "1";
    CUDA_HOME = "${cuda.cudatoolkit}";
    CUDA_PATH = "${cuda.cudatoolkit}";
    NVCC_PREPEND_FLAGS = "-I${cuda.cudatoolkit}/include";
  };

  buildPhase = ''
    runHook preBuild
    export HOME=$TMPDIR
    # setup.py imports torch, whose CUDA libs ship in the nvidia-* wheels.
    export LD_LIBRARY_PATH="$(find -L ${site}/nvidia ${site}/torch/lib \
      -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd:)"
    # nvcc needs a few GB per job; never more than 8 jobs.
    export MAX_JOBS=$(( NIX_BUILD_CORES > 8 ? 8 : NIX_BUILD_CORES ))
    ${buildVenv}/bin/python setup.py build_ext --inplace
    ${grpcTools}/bin/python lmcache/v1/transport/grpc/_proto_gen/_generate.py
    runHook postBuild
  '';

  # compileall is only a start-up speedup, so a failure must not fail the
  # build (`|| true`); lmcache/ 0.5.9 + patches compiles cleanly under 3.13.
  installPhase = ''
    runHook preInstall
    mkdir -p $out
    cp -r lmcache $out/
    # The extensions must exist: `import lmcache` swallows a missing one.
    for m in cuda_ops lmcache_native lmcache_redis lmcache_fs; do
      ls $out/lmcache/$m*.so >/dev/null
    done
    test -f $out/lmcache/lmcache_frontend/static/index.html
    di=$out/lmcache-${version}.dist-info
    mkdir -p $di
    cp PKG-INFO $di/METADATA
    cp lmcache.egg-info/entry_points.txt $di/entry_points.txt
    grep -qx 'Version: ${version}' $di/METADATA
    ${buildVenv}/bin/python -m compileall -q --invalidation-mode unchecked-hash \
      $out/lmcache || true
    runHook postInstall
  '';

  passthru = { inherit src sdist; };
}

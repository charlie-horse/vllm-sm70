# The vllm-sm70 plugin (sm70/): the `vllm_sm70` Python package plus its
# `_sm70_C` CUDA extension, built for sm_70 only against the same torch as
# vLLM's tree. It is apart from vLLM's tree, so a plugin edit never rebuilds
# vLLM. It is two derivations:
#   kernels  compiles `_sm70_C` from csrc/ and the build files only; a change
#            to sm70/vllm_sm70/ does not rebuild it.
#   (result) copies sm70/vllm_sm70/ and the kernels' .so files together and
#            adds the dist-info; it compiles no CUDA.
#
# Output layout (put it on PYTHONPATH after `tree`):
#   $out/vllm_sm70/                       package incl. _sm70_C*.so
#   $out/vllm_sm70-<version>.dist-info/   METADATA + entry_points.txt, so vLLM
#                                         finds the plugins via importlib.metadata

# Inputs: buildVenv (torch: any change rebuilds the kernels),
# cuda, the CUTLASS source from deps.nix, the sm70/ build files, and vLLM's
# patched source (vllmSrc, ./source.nix: BASE + series) for its csrc headers.
# sm70/csrc/custom_ar includes custom_all_reduce.cuh and
# custom_collective_common.cuh from it, so the bytes match what vLLM's _C was
# built from; any change to patches/ therefore rebuilds the kernels too.
{
  pkgs,
  lib,
  cuda,
  buildVenv,
  site,
  deps,
  vllmSrc,
  version ? "0.1.0",
}:
let
  root = ../sm70;

  # Only what setup.py and CMakeLists.txt read. setup.py reads
  # nix-entry_points.txt; setuptools reads pyproject.toml.
  kernelsSrc = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (root + "/csrc")
      (root + "/CMakeLists.txt")
      (root + "/setup.py")
      (root + "/pyproject.toml")
      (root + "/nix-entry_points.txt")
    ];
  };

  pySrc = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (root + "/vllm_sm70")
      (root + "/nix-entry_points.txt")
    ];
  };

  # $out/vllm_sm70/: only the compiled extension(s).
  kernels = cuda.backendStdenv.mkDerivation {
    pname = "vllm-sm70-kernels";
    inherit version;
    src = kernelsSrc;

    nativeBuildInputs = [
      cuda.cudatoolkit
      pkgs.cmake
      pkgs.ninja
    ];
    # setup.py drives CMake itself.
    dontUseCmakeConfigure = true;
    dontUseNinjaBuild = true;
    dontUseNinjaInstall = true;
    dontUseNinjaCheck = true;
    dontConfigure = true;
    dontStrip = true;
    dontPatchELF = true;

    env = {
      TORCH_CUDA_ARCH_LIST = "7.0";
      CMAKE_CUDA_ARCHITECTURES = "70";
      CMAKE_BUILD_TYPE = "Release";
      CUDA_HOME = "${cuda.cudatoolkit}";
      CUDA_PATH = "${cuda.cudatoolkit}";
      NVCC_PREPEND_FLAGS = "-I${cuda.cudatoolkit}/include";
      # Headers only; CMake never writes into it, so the store path is fine.
      VLLM_SM70_CUTLASS_DIR = "${deps.VLLM_CUTLASS_SRC_DIR}";
      # Headers only, read by sm70/CMakeLists for the custom_ar target.
      VLLM_SM70_VLLM_CSRC_DIR = "${vllmSrc}/csrc";
    };

    buildPhase = ''
      runHook preBuild
      export HOME=$TMPDIR
      # setup.py imports torch, whose CUDA libs ship in the nvidia-* wheels.
      export LD_LIBRARY_PATH="$(find -L ${site}/nvidia ${site}/torch/lib \
        -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd:)"
      # nvcc needs a few GB per job; never more than 8 jobs.
      export MAX_JOBS=$(( NIX_BUILD_CORES > 8 ? 8 : NIX_BUILD_CORES ))
      # --inplace copies the .so into vllm_sm70/, which src does not hold.
      mkdir -p vllm_sm70
      ${buildVenv}/bin/python setup.py build_ext --inplace
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall
      mkdir -p $out
      find vllm_sm70 -name '*.so' -exec cp --parents -t $out {} +
      ls $out/vllm_sm70/_sm70_C*.so >/dev/null  # the extension must exist
      runHook postInstall
    '';

    passthru.src = kernelsSrc;
  };
in
pkgs.stdenvNoCC.mkDerivation {
  pname = "vllm-sm70-ext";
  inherit version;
  src = pySrc;

  dontConfigure = true;
  dontBuild = true;
  # The .so files come from `kernels` as built.
  dontFixup = true;

  installPhase = ''
    runHook preInstall
    mkdir -p $out
    cp -r vllm_sm70 $out/
    cp -r ${kernels}/vllm_sm70/. $out/vllm_sm70/
    chmod -R u+w $out
    di=$out/vllm_sm70-${version}.dist-info
    mkdir -p $di
    printf 'Metadata-Version: 2.1\nName: vllm-sm70\nVersion: %s\n' ${version} > $di/METADATA
    cp nix-entry_points.txt $di/entry_points.txt
    ${buildVenv}/bin/python -m compileall -q --invalidation-mode unchecked-hash \
      $out/vllm_sm70 || true
    runHook postInstall
  '';

  passthru = {
    inherit kernels;
    src = pySrc;
  };
}

# GGUF support: vllm-gguf-plugin 0.0.5 from the PyPI sdist, built for sm_70
# (CUDA 12.6) against the same torch as vLLM's tree, plus the `gguf` Python
# package (gguf-py) from a pinned llama.cpp release tag. Neither is in the
# default `vllm`; `vllmGguf` (./vllm.nix) puts both on its PYTHONPATH.
#
# Output layouts (each goes on PYTHONPATH):
#   plugin  $out/vllm_gguf_plugin/                incl. _C_gguf*.so
#           $out/vllm_gguf_plugin-0.0.5.dist-info/ METADATA + entry_points.txt
#                                                  (`vllm.general_plugins: gguf`)
#   ggufPy  $out/gguf/, $out/gguf-<version>.dist-info/
#
# gguf-py's runtime deps (numpy, pyyaml, requests, tqdm) are in vLLM's set.
{
  pkgs,
  lib,
  cuda,
  buildVenv,
  site,
}:
let
  version = "0.0.5";

  sdist = pkgs.fetchurl {
    url = "https://files.pythonhosted.org/packages/ab/0d/608dd195cff255708a6b5edb931e9f705def22fefe78a253625ac1194e1c/vllm_gguf_plugin-${version}.tar.gz";
    sha256 = "4c786c5ee284bb616f3a72c54c423c08d7ea6247ef14108421520de4c923776f";
  };

  # llama.cpp tag b13000; gguf-py/pyproject.toml there says version 0.19.0.
  ggufTag = "b13000";
  ggufVersion = "0.19.0";
  ggufSrc = pkgs.fetchgit {
    url = "https://github.com/ggml-org/llama.cpp";
    rev = "8b8de44c287ae2390adbb7a6d7e251f514602c43";
    sparseCheckout = [ "gguf-py" ];
    hash = "sha256-HHhdYsP7bWSUKbS4ewv6RaPfD25Dbhfw/9bZxVb0TCQ=";
  };

  ggufPy = pkgs.runCommand "gguf-py-${ggufVersion}-${ggufTag}" { } ''
    mkdir -p $out
    cp -r ${ggufSrc}/gguf-py/gguf $out/
    grep -qx 'version = "${ggufVersion}"' ${ggufSrc}/gguf-py/pyproject.toml
    di=$out/gguf-${ggufVersion}.dist-info
    mkdir -p $di
    printf 'Metadata-Version: 2.1\nName: gguf\nVersion: %s\n' ${ggufVersion} > $di/METADATA
    ${buildVenv}/bin/python -m compileall -q --invalidation-mode unchecked-hash \
      $out/gguf || true
  '';

  plugin = cuda.backendStdenv.mkDerivation {
    pname = "vllm-gguf-plugin-sm70";
    inherit version;
    src = sdist;

    nativeBuildInputs = [ cuda.cudatoolkit ];
    dontConfigure = true;
    dontStrip = true;
    dontPatchELF = true;

    env = {
      TORCH_CUDA_ARCH_LIST = "7.0";
      CUDA_HOME = "${cuda.cudatoolkit}";
      CUDA_PATH = "${cuda.cudatoolkit}";
      NVCC_PREPEND_FLAGS = "-I${cuda.cudatoolkit}/include";
    };

    # setup.py builds the extension with torch's cpp_extension; `egg_info`
    # writes the entry points without building it.
    buildPhase = ''
      runHook preBuild
      export HOME=$TMPDIR
      # setup.py imports torch, whose CUDA libs ship in the nvidia-* wheels.
      export LD_LIBRARY_PATH="$(find -L ${site}/nvidia ${site}/torch/lib \
        -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd:)"
      # nvcc needs a few GB per job; never more than 8 jobs.
      export MAX_JOBS=$(( NIX_BUILD_CORES > 8 ? 8 : NIX_BUILD_CORES ))
      ${buildVenv}/bin/python setup.py build_ext --inplace
      ${buildVenv}/bin/python setup.py egg_info
      runHook postBuild
    '';

    # The extension must exist: without it the plugin silently falls back to
    # its Triton kernels.
    installPhase = ''
      runHook preInstall
      mkdir -p $out
      cp -r vllm_gguf_plugin $out/
      ls $out/vllm_gguf_plugin/_C_gguf*.so >/dev/null
      di=$out/vllm_gguf_plugin-${version}.dist-info
      mkdir -p $di
      cp PKG-INFO $di/METADATA
      cp vllm_gguf_plugin.egg-info/entry_points.txt $di/entry_points.txt
      grep -qx 'Version: ${version}' $di/METADATA
      grep -qx 'gguf = vllm_gguf_plugin:register' $di/entry_points.txt
      ${buildVenv}/bin/python -m compileall -q --invalidation-mode unchecked-hash \
        $out/vllm_gguf_plugin || true
      runHook postInstall
    '';

    passthru = { inherit sdist ggufSrc; };
  };
in
{
  inherit plugin ggufPy;
}

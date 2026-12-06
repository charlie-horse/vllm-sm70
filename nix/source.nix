# Upstream vLLM at the tag in ../patches/BASE, with the patches listed in
# ../patches/series applied in that order (the files scripts/regen-patches.sh
# writes). With an empty series this is the stock upstream source, with the
# same store path as the plain fetch.
{ pkgs, lib }:
let
  version = "0.35.0rc1";
  base = lib.trim (builtins.readFile ../patches/BASE);

  upstream = pkgs.fetchFromGitHub {
    owner = "vllm-project";
    repo = "vllm";
    # v0.35.0rc1 (must match patches/BASE)
    rev = "76491c69304a0da39d7a99d591000285745a0206";
    hash = "sha256-5b8/NKQnFWhhfPVFAMe9iWlUU8IJDzeij4x7Djqs/qs=";
  };

  # One file name per line; blank lines and '#' comments are skipped.
  series = lib.filter (l: l != "" && !lib.hasPrefix "#" l) (
    map lib.trim (lib.splitString "\n" (builtins.readFile ../patches/series))
  );
  patches = map (n: ../patches + "/${n}") series;
in
assert lib.assertMsg (base == "v${version}")
  "patches/BASE is ${base}, but nix/source.nix fetches v${version}";
if patches == [ ] then
  upstream // { inherit version; }
else
  (pkgs.applyPatches {
    name = "vllm-${version}-sm70-source";
    src = upstream;
    inherit patches;
    # No fuzz: a patch that went stale after a rebase must fail, not land
    # in the wrong place.
    patchFlags = [
      "-p1"
      "--fuzz=0"
      "--no-backup-if-mismatch"
    ];
  })
  // {
    inherit version;
  }

# Patches for the LMCache 0.5.9 sdist (docs/pins.md), in order.
# ../../lmcache-build.nix applies them with
#   patchFlags = [ "-p1" "--fuzz=0" "--no-backup-if-mismatch" ];
# (this is nix/patches/lmcache, not the top-level patches/ series, which is
# vLLM-only)
# `checks.<system>.lmcache-patches-apply` checks they apply to the pinned sdist.
[
]

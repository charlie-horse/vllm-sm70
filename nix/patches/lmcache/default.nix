# Patches for the LMCache 0.5.9 sdist (docs/pins.md), in order.
# ../../lmcache-build.nix applies them with
#   patchFlags = [ "-p1" "--fuzz=0" "--no-backup-if-mismatch" ];
# (this is nix/patches/lmcache, not the top-level patches/ series, which is
# vLLM-only)
# `checks.<system>.lmcache-patches-apply` checks they apply to the pinned sdist.
[
  # Round each sliding window up to whole KV blocks, so a window smaller
  # than one block (Qwen4's DFlash2 draft) passes the server's check
  # (details in the patch header).
  ./0001-sliding-window-whole-blocks.patch
]

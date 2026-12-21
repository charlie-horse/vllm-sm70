# SPDX-License-Identifier: Apache-2.0
"""SM70 model registrations: flint_sm70/, inkling2_sm70/, muse_glimmer_sm70/,
qwen/, qwen4_sm70/, qwen4_gguf/."""

_registered = False


def register() -> None:
    """Area hook, called by vllm_sm70.register(). Idempotent.

    A failure raises and leaves the hook unregistered, so a retry runs the
    sub-registrations again.
    """
    global _registered
    if _registered:
        return
    # Flint's glm47_sm70 reasoning parser (light import, no GPU needed).
    from vllm_sm70 import reasoning  # noqa: F401
    from vllm_sm70.models import (
        flint_sm70,
        inkling2_sm70,
        muse_glimmer_sm70,
        qwen,
        qwen4_gguf,
        qwen4_sm70,
    )

    flint_sm70.register()
    inkling2_sm70.register()
    muse_glimmer_sm70.register()
    qwen.register()
    qwen4_sm70.register()
    qwen4_gguf.register()
    _registered = True

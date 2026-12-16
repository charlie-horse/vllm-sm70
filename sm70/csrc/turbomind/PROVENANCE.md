# TurboMind SM70 GEMM core and ops: provenance

Source: 1CatAI/1Cat-vLLM at commit `4d57473db67e`, `csrc/sm70_turbomind/`
and `csrc/sm70_policy.h`. License: Apache-2.0. The files under `lmdeploy/`
derive from LMDeploy TurboMind (Apache-2.0, `lmdeploy/LICENSE`,
`lmdeploy/NOTICE`); the source does not record the LMDeploy commit.
`ops/nvfp4_tm_gemv_sm70.cu` is original to vllm-sm70 (Apache-2.0, copyright
contributors to the vLLM project). Line counts are `wc -l`. Check with
`sm70/tools/check_turbomind_provenance.py`.

## Status values

| status | meaning |
|---|---|
| verbatim | byte-identical to the source file |
| trimmed | deletions only, plus the two `#ifdef VLLM_SM70_TM_AWQ` / `#endif` guard lines in `sm70_884_4.cu` |
| rewritten | edited, see the per-function list below |
| new | no source counterpart |
| external | taken from upstream LMDeploy, not from the source |

## Files

| new path | source path | status | lines | sha256 |
|---|---|---|---|---|
| `sm70/csrc/turbomind/lmdeploy/LICENSE` | `-` | external | 201 | `811e05b43b0d985814c7ffd0a1d0b93e9166e6f0271245d540302505734528ba` |
| `sm70/csrc/turbomind/lmdeploy/NOTICE` | `-` | new | 32 | `428bb8ec53053ec740656257dbd954c5ac9290a520b8ae54aa658884d78236d6` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/allocator.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/allocator.cc` | verbatim | 159 | `2805256f5ad037c0cf1e729bd1f292a226fd3f760377482eedee7b2e777128be` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/allocator.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/allocator.h` | verbatim | 247 | `a8ab1702fdd9a1488a30c778b1c32067aef50d500c52c4cfe60348729e8f22fc` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/buffer.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/buffer.cc` | verbatim | 98 | `2eac88e78394f5ebdd885496801ca2f8d5a83e32e53d80692575b08f87f5e13a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/buffer.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/buffer.h` | verbatim | 390 | `9a95cd976450e9c7491b62b7eea3d520b1733d97d7ac914df40c26851c258f06` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/check.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/check.cc` | verbatim | 90 | `9eac0ea84a6b0c16f1593bc24b0bca3a9dc6bac667b64010753a23471ff81bf6` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/check.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/check.h` | verbatim | 143 | `830fdf749d3b4b86f7802dd5bb01d65c09ca7a877381977f52884c469de60038` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/common.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/common.h` | verbatim | 24 | `996d7ba38ab4fcf1b0ec97162e1c2c1053a7568b2954e968082b0571621c159a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/context.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/context.cc` | verbatim | 144 | `f06b050b5fde7363aa4619011575db2ae6c77d6e2293a0c84b7cabe24278395a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/context.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/context.h` | verbatim | 43 | `12d8d8bae0e50cc9e2a1106e6c0a24bf80e80a5bd772837b2fc3ca6552d02662` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/copy.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/copy.h` | verbatim | 140 | `990a3f818974fdb314a889ee41d9d1750bcbc6c024bbf1fdd952dc2567afe6e4` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/core.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/core.h` | verbatim | 31 | `440d8f60b6b5f9ed33b053cb37d15d7d2f72096ef68d82c12a800c7a79319cc5` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/data_type.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/data_type.h` | verbatim | 350 | `49adb973b870bb89e7572da307e196edb9b9cbfd5f17a941c940faa19b34ba6a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/layout.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/layout.cc` | verbatim | 153 | `44919c15b4da0f7101bb2d21ae15077f29496cb8036266904e1921ebd8b78ea3` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/layout.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/layout.h` | verbatim | 195 | `c64b72c76e8a8422e1b558c100beb1d0a47eb8fb2953bb23def423fd98751114` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/ranges.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/ranges.h` | verbatim | 35 | `3d6f72f3cf47b515d0ddb7b03e57efcf6becc20455b2bf1150e70bcf13c79c86` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/serdes.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/serdes.h` | verbatim | 278 | `8273a7b3ccd5173b4759f2c165ee3315241e75960047f188f1f6e2d39acf1629` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/stream.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/stream.cc` | verbatim | 19 | `e1c4500f12402702802cdf889a34ab194093db30f9481493d444fef9f36eff7e` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/stream.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/stream.h` | verbatim | 160 | `d157f2bdd2ad6f8eb988fbec35ff6808d63ddb90f4568e6ad9f6f0cfc16be934` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/core/tensor.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/core/tensor.h` | verbatim | 415 | `f45aa75ae734d7ecbff0eb4180c54fc7ae60d4670fce5e59fa4eb2572bb75d2a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/attention/quantization.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/attention/quantization.h` | verbatim | 871 | `997ca2c16bc047c7c219039800bca1d3b0a75668c95c0fce88d289e1a4d50419` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/array.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/array.h` | verbatim | 219 | `0b05361e2de4b6a13bcb3761f1e743c168d1c98dbba3463854d711e74eb2361c` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/array_ops.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/array_ops.h` | verbatim | 511 | `4e8a07ae04dc1d4cc194357ded24e441c39a3f735442c4dd4624fe802f5140ea` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/common.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/common.h` | verbatim | 76 | `cc57ba9e7806a4348f44081625c721c6f683e1b49749f7271dedeb13e1e42246` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/data_type.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/data_type.h` | verbatim | 36 | `707fce6edf227e94a32444491be4c6af3fa1cc85ace561c8d3174137013c7730` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/layout.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/layout.h` | verbatim | 148 | `233251bfea729014be2168b508a325e2c3ab31fac5ce71eb58a10ab05b201139` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/math.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/math.h` | verbatim | 86 | `1d5a444fac3663b41b30571a9dd18381c930cb7d341bc05b5c1e7d51e36b41a1` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/meta.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/meta.h` | verbatim | 52 | `9b70b53f5f49695c7880be3caa9c021b36b5580c1be2a2ea28efb520f54cb8e7` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/mma.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/mma.h` | verbatim | 212 | `c978b646408d9ddb9ebb8ec4b7e07c68725c63e076be77f7af877ca8ee61bc70` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/smem.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/smem.h` | verbatim | 106 | `c713377bdcd0b9b0a619e1eed6e0b06782015421e085533e392f38d259076a46` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/sub_byte_ptr.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/sub_byte_ptr.h` | verbatim | 51 | `a10a8c8f127c8136c133c65f222f4ac80e2e26bac142c110eff8a5c015c7c95a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/core/sync.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/core/sync.h` | verbatim | 65 | `b280b9c98f980980f0ae4f2f42f7d919048f4e896f5fdc73a71018b2628b6e05` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/config_sm70_s884.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/config_sm70_s884.h` | verbatim | 230 | `902560efd78cda8bbb24c67ab0fa7b00024eb9e9dd899e064f47153be25cef10` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/mma_sm70.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/mma_sm70.h` | verbatim | 76 | `e885b4d2f0ffc95776589cbe3307559341e825e920a471b4208d6aeaa8c73f6a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/operand_simt.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/operand_simt.h` | verbatim | 175 | `2cbef319d164be7fb5ab7df415262264d0d14bc01048422023c07f22e6b4be04` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/operand_sm70_s884.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/operand_sm70_s884.h` | verbatim | 247 | `a0f9ac1925113a7e9669b37f27d655444b25fa942a42ce05d48b5e34e0844e0c` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/operand_sm80_s16816.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/operand_sm80_s16816.h` | verbatim | 249 | `fac23c12dfcedfaba0f3acdbbd3ec13b2b900aff2af3bc12f0d5517afe566c8e` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/smem_copy_simt.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/smem_copy_simt.h` | verbatim | 102 | `73eab9555cdef9413e996238c17e51c60c4cb45799c96f6615438f72f0be05ca` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/smem_copy_sm70.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/smem_copy_sm70.h` | verbatim | 113 | `408368b786b93cd88e498513ac71fa9470e8854bdeebe00217d333db520b8482` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/smem_copy_sm80.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/smem_copy_sm80.h` | verbatim | 207 | `8aac917b3b9260eb426778da6e732193fa32f02875b49fc7693ac41832ec8287` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/arch.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch.h` | verbatim | 51 | `097ea44bbf387e5f8c9b7e29c3dc21819f39c9a32a27252d1c8eaa28544993e4` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/batch_kernel_sm70.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/batch_kernel_sm70.h` | verbatim | 34 | `f90520e58da79ae866b80e5bc74f28e1280455f3e8cd35fc76b246c25c360f4f` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/cast.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/cast.cu` | verbatim | 259 | `dc6916f87158cbb4f5793ba4f6e819f9669cbea4e0b3893278349db841ec999d` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/cast.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/cast.h` | verbatim | 47 | `a789b2077086b04e15f4477773d387509ce8db3551dfd0dacdf4f70c1cf19c8e` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/context.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/context.cu` | verbatim | 249 | `d01208e44c4f1b042016fc844e8bf75d38f83b620392d50cdd204be243e4a22f` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/context.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/context.h` | verbatim | 68 | `7733c7d48a52ff119cba30c0da663f2c935d49910c2df293651fa2ca12e63dc9` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/convert.cuh` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/convert.cuh` | verbatim | 294 | `a064561b17a51a5bf8cda33938a6b88da6a790868da9b2badad1d8287b384395` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/convert.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/convert.h` | verbatim | 40 | `4a82906344f11f3ecfeadbbbb7c3d4492cbeefba8c2c445ff52d9193e6d411ee` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/convert_v3.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/convert_v3.cu` | verbatim | 297 | `ae7dac8138c29f2755d1d436ae72dd6aa41269c690d2b564fcba50c1ab36bced` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/cp_async.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/cp_async.h` | verbatim | 211 | `db83410c0c2802ecf208d384129eab5a2c37e8425b3b78785b5e06ddd927a5ed` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/cta_map.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/cta_map.h` | verbatim | 259 | `4e5b1659fbab95c83dc82f8764778a96ba955a13456bd38813a8fe195552c9be` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/desc.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/desc.h` | verbatim | 204 | `622999b327471c94e443d081b196c8ede1f54d4065fc9d6f8b35bfb193012460` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/dispatch_cache.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/dispatch_cache.cu` | verbatim | 308 | `9164f65eee33b5aa6beb4bec7e387daf9850f584fe5105c0c825cbd0dd37b81b` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/dispatch_cache.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/dispatch_cache.h` | verbatim | 32 | `bd6f75686c5221a81f1ac5774169ca259ce14b0645baee756ed6a4fbd314f8e2` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/epilogue.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/epilogue.h` | verbatim | 857 | `aa8e8173a4fa00f689fcc38df8f6b90bae42ade04bf79d6e47961ffa4c1dba45` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/format.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/format.h` | verbatim | 97 | `78db090a5d90d71ef91e97bc8e31836cdb8d0bf08edeb972a2fc82e181fa2e50` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/gemm.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/gemm.cu` | rewritten | 1152 | `9ba3fec2abc335ea6adb5ce5d21a3b0dff0e2ca1f99c09d2906d7eb4df85361e` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/gemm.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/gemm.h` | verbatim | 52 | `208e7b625bb5e7f33985de3be3eaee8c5dc856197d10d843131bb9c21d6b6eec` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/gemm_universal.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/gemm_universal.h` | verbatim | 252 | `2e7961392137a5a5ca0395fea6f388a95d96593c0c6bbadfb3f7a09ddb0bc3d4` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/iterator.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/iterator.h` | verbatim | 62 | `9a96272032696dad66e28be009012561fd98d9796dea47bade1e8a1bd16dd6b7` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/iterator_sm70.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/iterator_sm70.h` | verbatim | 319 | `b7db284715a1f180dec573074896186d8355c082c20b86ec79a8e22eb306d12c` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel/sm70_884_16.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel/sm70_884_16.cu` | verbatim | 35 | `99500bb46167755c497f1fcdfc0108251d849299a8a000548b801701571a3d8d` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel/sm70_884_4.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel/sm70_884_4.cu` | trimmed | 244 | `7b7ebc846a08a628eb46ffd14f784b94268ede1196a7492a86ed79989d8e7aee` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel/sm70_884_8.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel/sm70_884_8.cu` | trimmed | 128 | `ee25256ffbb6a8a41bf86d86bd9a99971a3bfd8552ab7e90d9df517dd57f3fe0` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel.cu` | verbatim | 305 | `3c7e07df633e87924f08bbd2f03295402baf1105e3358e01a31609be3405cc05` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel.h` | verbatim | 122 | `b477aff18366692b98889ab73078f516a9810001a98a43f0a5729c5f7f9e3390` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel_impl.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/kernel_impl.h` | verbatim | 309 | `f73d3064a31045c921f7154d27fd11712c43cb17597498e36e53b340074b67bd` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/lattice_codebooks.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/lattice_codebooks.h` | verbatim | 1126 | `f5b8962a7a2722a44d0a209a9fbafee4f1482fd2ad7953a8d61c9212ececa22c` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/lattice_transform.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/lattice_transform.h` | verbatim | 86 | `9cab95b6918f42504b4a0b73831cdff052a25749b9f97344ab372f8541d224d1` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/mainloop_sm70.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/mainloop_sm70.h` | verbatim | 425 | `45fc6801338ab706a2e8393e4d8cda24416ae0cc1101061771a8eaeccdb449ec` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/matrix_ptr.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/matrix_ptr.h` | verbatim | 114 | `71184e0e4529902b48cc3edf50c08c53d518024849a86262f78c4018173a6b6e` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/moe_utils_v2.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/moe_utils_v2.h` | verbatim | 64 | `c9ec92b8898106ddcf52273c49b1534fb909b4bafaac9d4d6776b1650e74cf4a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/operand.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/operand.h` | verbatim | 66 | `4f68b196a997b3ca4187b31c3a831b6ce20937883e0ebb374bf4d48e97d84fb1` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/predicate.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/predicate.h` | verbatim | 55 | `a7dc394324dc6ca8e78b56fd1098e2b9e54595c609221f733c143d214a6031d7` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/registry.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/registry.h` | verbatim | 59 | `764e94d5e32c8578f482b304d16829d0e36778cf4998388bb5d9b38cdc208fa8` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/scheduler_sm70.cuh` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/scheduler_sm70.cuh` | verbatim | 272 | `2aef17b2ac33bf1860b102b2c17d2ce11d2e7ee9dbe7c90c9b525be8d3deaa0a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/simt.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/simt.h` | verbatim | 19 | `bc900c794e2c8011f695ac6883a93d745abb2fb4f6f941a683780fb7eb793fb8` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/sm70_dflash_context.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/sm70_dflash_context.h` | verbatim | 24 | `0c8a8996c2190cdf77349e0b41b145ef23e583be668840cc6df4e2c1c761e388` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/smem_copy.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/smem_copy.h` | verbatim | 200 | `c8be68e9814f9704b7e39bca229f3b65595e94862008c0ca14f82e062e5f97c4` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/thread_group_map.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/thread_group_map.h` | verbatim | 117 | `255926f390bf9adb7410a19cef03619fb98eb51f3bce655c2350bf1b11f4ab9d` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/thread_map.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/thread_map.h` | verbatim | 246 | `9ef1489aee635e4db5b8973d0a0edccd0a00af7e8eb3f396fb21ae50fed16019` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tiled_mma.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tiled_mma.h` | verbatim | 236 | `8e2920c10cc60d808a10099ae6cac17a44e97e3a53a2ff4b7fd5a6744ababe06` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/transform.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/transform.h` | verbatim | 413 | `e783882dba8a4b817e9b7eedb6c03f16327e6ade4263250a17dce2493afe576a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/cache_utils.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/cache_utils.cu` | verbatim | 41 | `24bafc9c9c939351f665c1c131c464410b330fede344bd3cac08aa41d5e8cf8a` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/cache_utils.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/cache_utils.h` | verbatim | 21 | `834a84414c9beba8035775a5f04e39838cf853d4c6ff7bab39d747420efdaaae` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/measurer.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/measurer.cu` | verbatim | 89 | `9728cc35d7e299cda581428b17eb449f9bc8a84e6762f83e4659172c130dfd0c` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/measurer.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/measurer.h` | verbatim | 41 | `d4dce95c925d643e419cb6300c756d2526e8ffee5c5561d6c3635f3f289294b0` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/params.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/params.cc` | verbatim | 104 | `2c86d113c8c61c67e0cebfd4fcf38d843ce3b18982e6ed80a927310370bc4b87` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/params.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/params.h` | verbatim | 41 | `2a6c8c3ca72a66627aa4fed5d388afc837ca931fc7cb93fe493b81e61a5de792` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/sampler.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/sampler.cu` | verbatim | 79 | `0f4b3169df0cf207cb8cc9821dad0780ac38003b83781e327dbd433bc09b7125` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/sampler.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/sampler.h` | verbatim | 23 | `491d2960e6afdb71b104fa107e0fddfb568cf131992de15cba322f560065e38e` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/stats.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/stats.h` | verbatim | 46 | `145f22f12fb59010489706d7cbf83921c1f81b919d20804f6008613bda1afb24` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/stopping_criterion.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/stopping_criterion.cc` | verbatim | 36 | `e3e58c9e349f4407f65a04d0400677ee7c2f811c8de534ca9295ebb9830c039d` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/stopping_criterion.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/tuner/stopping_criterion.h` | verbatim | 16 | `c8a36e5f5ee3c4f5c5d44a97343d506b5658fb6e162a34f0cedaf94e91622ed9` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/types.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/types.h` | verbatim | 278 | `b0798ea7459eada8e94ec8e0d55cc457b1b1f1b0ac32b6535e07bb85371f1a79` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/unpack.cu` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/unpack.cu` | verbatim | 117 | `7e1560f2e5c6de54472ef936c0a73a6496bc34d3b9a09c0a00995e4cc65766fb` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/kernels/gemm/utils.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/utils.h` | verbatim | 150 | `f5abc2ac819a84a3e9a0cef5b8996f58624ddc68d40213300797dc04f9308b9e` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/macro.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/macro.h` | verbatim | 9 | `14e4c9f91a57249d14a3cb8602d35eb99d5af705c869295dff12748a923ec0ad` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/cuda_bf16_wrapper.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/cuda_bf16_wrapper.h` | verbatim | 21 | `44075cca67013e32baaf5818699505039e2f8d22716db62c390cf5546ae0a7ee` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/cuda_utils.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/cuda_utils.h` | verbatim | 192 | `bdfc84595c32162a60e4b52c01a7755dcb89363615156e5db757d1c284ca3564` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/logger.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/logger.cc` | verbatim | 65 | `b15fd4531c0e186a611ee3f59bb294b243c3e7ac291aa6e81926a969662d35cc` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/logger.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/logger.h` | verbatim | 124 | `14c40ed2f7fe82a913cc333d5043221caa0fff6de3bc850be52a360008c0cc2d` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/monotonic.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/monotonic.h` | verbatim | 43 | `519deaf54ae7202e451bb5f90fb192610d3323cbaf56e8419d89c8bf63b26eaa` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/parser.cc` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/parser.cc` | verbatim | 39 | `cf1167c34048cd0e1cf78ce823f95aefd406059c5715c6a0850fec41d82220a6` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/parser.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/parser.h` | verbatim | 30 | `5644190d0b80adddedcbac37934b72c78b74d251c1f69e4563985c7876aa0773` |
| `sm70/csrc/turbomind/lmdeploy/src/turbomind/utils/string_utils.h` | `csrc/sm70_turbomind/lmdeploy/src/turbomind/utils/string_utils.h` | verbatim | 84 | `7caae49d69950416a3c227150d73490fc70abe77ea660f873f95275ec3b3befe` |
| `sm70/csrc/turbomind/ops/gemm_runtime.cpp` | `csrc/sm70_turbomind/ops/gemm_runtime.cpp` | rewritten | 896 | `1565fddf8f22f26f2f935a0af2eba0535d60556752412f53f1639de7040ad9d9` |
| `sm70/csrc/turbomind/ops/gemm_runtime.h` | `csrc/sm70_turbomind/ops/gemm_runtime.h` | trimmed | 86 | `1082262db91911f54016bbdb4cd2626bb5b3c810154ef794eea840be33250021` |
| `sm70/csrc/turbomind/ops/gguf_dmv13_core.cuh` | `csrc/sm70_turbomind/ops/gguf_dmv13_core.cuh` | rewritten | 277 | `1c5c34e722519bc42a6d4347985a0029d639169d6df1fc2fe596a5f0753b4ad7` |
| `sm70/csrc/turbomind/ops/gguf_tmq_dense_sm70.cu` | `csrc/sm70_turbomind/ops/gguf_dmv13_core.cuh` | rewritten | 174 | `16c65f0c7902237f6cb83a0069dc84c2498c4d68c5ede9053d04b9b6915f239b` |
| `sm70/csrc/turbomind/ops/gguf_tmq_moe_sm70.cu` | `csrc/sm70_turbomind/ops/gguf_moe_gu_sm70.cu` | rewritten | 411 | `3594ad888418d87c0d97374128f457339c4d64494058c4fdf041990aca184c8b` |
| `sm70/csrc/turbomind/ops/nvfp4_tm_gemv_sm70.cu` | `-` | new | 481 | `a9a711968588d0c936351b8cbfee1e220c0aead2dcaef91526fb5eb918fa331e` |
| `sm70/csrc/turbomind/ops/packed_gemm.h` | `csrc/sm70_turbomind/ops/packed_gemm.h` | verbatim | 76 | `da56a140b05e0c21baa37400110871a0600236b536102997ef86f1ac155b5b1f` |
| `sm70/csrc/turbomind/ops/qwen38_prefill_cutlass.cu` | `csrc/sm70_turbomind/ops/qwen38_prefill_cutlass.cu` | rewritten | 127 | `c99a0a489487d381a9809dde7c1ce54a6f966c02f56eb94e3b6f3af41ba39e92` |
| `sm70/csrc/turbomind/ops/qwen38_prefill_cutlass.cuh` | `csrc/sm70_turbomind/ops/qwen38_prefill_cutlass.cuh` | verbatim | 13 | `51aaa6486cebfbbb82ab0a8edd3296ed3bf4dcdca7fd7f653fc96662dbbbdfa0` |
| `sm70/csrc/turbomind/ops/sm70_policy.h` | `-` | new | 8 | `2a17a9b0d8c56e20d498fca3170ff965925786425e8ffe84a0a128e6042745ae` |
| `sm70/csrc/turbomind/ops/tm_awq_sm70.cu` | `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` | rewritten | 737 | `348203d48d4bb6e3bec19104c98b3cb9a73462432c0ca90539b0352273147620` |
| `sm70/csrc/turbomind/ops/tm_config.h` | `csrc/sm70_policy.h` | rewritten | 244 | `8ba2e7e81730a0eb3ebea9f7f5c906fece2aab7a4039bbca9d59073f5e4a0352` |
| `sm70/csrc/turbomind/ops/tm_f16_sm70.cu` | `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` | rewritten | 368 | `3a32b899243d3a37627dfbaec05c9c887e929943c7266453c3aa195d0ded12bb` |
| `sm70/csrc/turbomind/ops/tm_fp8_sm70.cu` | `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` | rewritten | 606 | `9721677210882df94ff183f2737bcb55d2c8ce6b010e5a163b64e662573ffd51` |
| `sm70/csrc/turbomind/ops/tm_moe_sm70.cu` | `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` | rewritten | 3413 | `d0d6e8da51e412b3561adf6ccbea2e681994761008f3d7e36659ff915a0e2213` |
| `sm70/csrc/turbomind/ops/tm_nvfp4_sm70.cu` | `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` | rewritten | 284 | `768704c984b8b0c0f58edb9bf76199f2938417059d592477d5acb47d1abce55a` |
| `sm70/csrc/turbomind/ops/tm_ops_common_sm70.cuh` | `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` | rewritten | 115 | `d971e58836fbf1ec04c62855eee581d795295d99f7bb718e07316ff3f43469b7` |
| `sm70/csrc/turbomind/ops/tm_registry_sm70.cu` | `csrc/sm70_turbomind/ops/tm_registry_sm70.cu` | verbatim | 38 | `9025732862826d2bd1322da9be4157578c7e3db45b13cde725f88f3f57af73d8` |
| `sm70/csrc/turbomind/sources.cmake` | `-` | new | 95 | `e2a67d47e93d7ea1035d7c0fd8daa0b1127f5fa5cd5d70a2a29c8c05ca480594` |
| `sm70/csrc/sm70_tile_runtime_signal.cuh` | `csrc/sm70_tile_runtime_signal.cuh` | verbatim | 49 | `91f2977cbdd206c7bbf37f40330fcd99a1266f04da585b713f1c4e514982c350` |

## Changes from the source

### GEMM core

- `lmdeploy/.../kernel/sm70_884_4.cu` (trimmed): deleted
  `#include "sm70_policy.h"`, `PaddedActivationConfig`, the GGUF kernel
  impls and registry blocks, `Config_U2_Affine`, `Config_MXF4`, and the
  `Qwen38CacheB` / `Qwen38W13TailN64` NVF4 entries. The `Config_U4_d` g128
  and `Config_U4_g` blocks are wrapped in `#ifdef VLLM_SM70_TM_AWQ`.
- `lmdeploy/.../kernel/sm70_884_8.cu` (trimmed): deleted the
  `Config_U8_Affine` block.
- `ops/gemm_runtime.h` (trimmed): deleted the MXFP4 and GGUF `TuneKeyKind`
  values (the rest keep their numbers) and the MXFP4 declarations.
- `ops/gemm_runtime.cpp` (rewritten):
  - includes `tm_config.h`; tune keys and caches no longer carry a policy
    or engine owner; `runtime()` is one process-wide `TurboMindRuntime`
    with `generation`, `release()` and `tm_runtime_close()`;
  - MXFP4 functions deleted;
  - `tune_small_shapes_enabled`, `fp8_tune_small_shapes_enabled` and
    `nvfp4_tune_small_shapes_enabled` default to 0 (source: 1);
  - `fp8_dense_tune_max_m` / `nvfp4_dense_tune_max_m` fall back to 64
    (source: 16);
  - ops registered in `_sm70_C`: `sm70_gemm_configure_workspace`,
    `sm70_gemm_workspace_storage`, `sm70_gemm_import_cache`,
    `sm70_gemm_export_cache` (source schemas minus `str? native_policy`) and
    `tm_runtime_close`.
- `ops/tm_config.h` (rewritten from `csrc/sm70_policy.h`,
  `sm70_policy_fields.inc`, `sm70_runtime_state.h`): the knobs the kept code
  reads, under the source's env names, read in one cached `getenv` pass and
  fixed at first use. Kept API: `PolicyField`, `policy_name`,
  `policy_value`, `policy_atoi`, `policy_exact_one`,
  `policy_dispatch_override`, `parse_gemm_targets` (copied),
  `policy_gemm_targets`, `diagnostic_counter`. Dropped: policy tokens and
  scopes, the runtime-state ABI, the Marlin policy. Defaults
  `kFp8DenseTuneMaxMDefault`/`kNvfp4DenseTuneMaxMDefault` 64,
  `kBatchGemmLayoutsDefault` true, `kAwqWarmupMaxMDefault` 64 come from
  `vllm/platforms/runtime_defaults.py` (applied there for cc 7.0).
- `lmdeploy/.../kernels/gemm/gemm.cu` (rewritten): in the tuning `launch`
  lambda, a spec that asks for more split-K than the workspace holds runs
  with the largest split count that fits instead of returning -1.
- `ops/sm70_policy.h` (new): a shim that includes `tm_config.h`, so
  `gemm.cu`, `dispatch_cache.cu` and `sm70_dflash_context.h` stay verbatim.
- `sources.cmake` (new).

### Ops split out of `awq_sm70_gemm.cu`

`csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` (10913 lines) is split into the
files below with each function body unchanged.
`ops/qwen38_prefill_cutlass.cu` differs from the source only in its include
(`sm70_policy.h` -> `tm_config.h`) and comments.

**`ops/tm_ops_common_sm70.cuh`** (4 definitions)

| source lines | definition |
|---|---|
| 46-62 | `sm70_silu_and_mul_fp16_kernel` |
| 64-75 | `sm70_silu_and_mul_fp16_out` |
| 77-94 | `sm70_silu_and_mul_interleaved_fp16_kernel` |
| 96-108 | `sm70_silu_and_mul_interleaved_fp16_out` |

**`ops/tm_f16_sm70.cu`** (15 definitions)

| source lines | definition |
|---|---|
| 193-208 | `silu_and_mul_interleaved` |
| 971-976 | `validate_f16_weight` |
| 978-994 | `validate_f16_input` |
| 996-1025 | `validate_f16_gate_mul_input` |
| 1115-1120 | `warp_reduce_sum` |
| 1690-1749 | `sm70_f16_gate_mul_kernel` |
| 2418-2426 | `interleave_gated_silu_cols` |
| 4051-4061 | `sm70_f16_prepare` |
| 4849-4936 | `sm70_f16_gemm_out` |
| 6016-6039 | `sm70_f16_gate_mul_out` |
| 6053-6073 | `sm70_f16_gemm` |
| 6249-6251 | `sm70_f16_prepare` |
| 6260-6262 | `sm70_f16_gemm` |
| 6391-6394 | `sm70_f16_gemm_out` |
| 6550-6553 | `sm70_f16_gate_mul_out` |

**`ops/tm_fp8_sm70.cu`** (20 definitions)

| source lines | definition |
|---|---|
| 957-969 | `validate_fp8_inputs` |
| 2318-2318 | `kFp8PrefillDequantThreads` |
| 2319-2319 | `kFp8QuantValuesPerWord` |
| 2320-2320 | `kFp8OutputColumnsPerTile` |
| 2322-2371 | `fp8_sm70_dequantize_kernel` |
| 2373-2416 | `fp8_sm70_dequantize_out` |
| 3679-3810 | `fp8_sm70_prepare` |
| 4254-4353 | `fp8_gemm_sm70_out` |
| 4355-4362 | `sm70_fp8_prefill_cutlass_gated_silu_enabled` |
| 4364-4400 | `fp8_gemm_sm70_prefill_dispatch_out` |
| 4776-4834 | `fp8_gemm_sm70_out_auto` |
| 4836-4847 | `fp8_gemm_sm70_out_meta` |
| 6218-6224 | `fp8_sm70_prepare` |
| 6226-6231 | `fp8_sm70_dequantize_out` |
| 6287-6294 | `fp8_gemm_sm70_out` |
| 6296-6304 | `fp8_gemm_sm70_prefill_prescaled_out` |
| 6306-6315 | `fp8_gemm_sm70_prescaled_m1_out` |
| 6317-6324 | `fp8_gemm_sm70_prefill_dispatch_out` |
| 6376-6381 | `fp8_gemm_sm70_out_auto` |
| 6383-6389 | `fp8_gemm_sm70_out_meta` |

**`ops/tm_nvfp4_sm70.cu`** (6 definitions)

| source lines | definition |
|---|---|
| 943-955 | `validate_nvfp4_inputs` |
| 3933-4049 | `nvfp4_sm70_prepare` |
| 4479-4563 | `nvfp4_gemm_sm70_out` |
| 6241-6247 | `nvfp4_sm70_prepare` |
| 6334-6340 | `nvfp4_gemm_sm70_out` |
| 6342-6348 | `nvfp4_gemm_sm70_prescaled_out` |

**`ops/tm_moe_sm70.cu`** (55 definitions)

| source lines | definition |
|---|---|
| 110-112 | `sm70_profile_trace_enabled` |
| 114-125 | `sm70_scalar_type_name` |
| 127-138 | `sm70_capture_status_name` |
| 140-151 | `sm70_capture_status_bit` |
| 153-174 | `maybe_log_sm70_moe_route_once` |
| 6082-6092 | `select_awq_moe_dispatch_policy` |
| 6264-6267 | `sm70_fp8_moe_prepare_vec_enabled` |
| 6563-6577 | `awq_moe_fill_strided_ptrs_kernel` |
| 6581-6633 | `awq_moe_build_strided_ptrs` |
| 6793-6860 | `awq_moe_single_token_exact_layout_prepare_kernel` |
| 6862-6935 | `awq_moe_single_token_exact_layout_prepare` |
| 6937-6942 | `awq_moe_gemm_sm70_out` |
| 6944-6948 | `awq_moe_gemm_sm70_per_expert_dispatch_out` |
| 6950-6957 | `awq_moe_gemm_sm70_out_impl` |
| 6959-7099 | `awq_moe_single_token_prepare_kernel` |
| 7318-7333 | `awq_moe_single_token_weighted_reduce_kernel` |
| 7335-7366 | `awq_moe_single_token_weighted_reduce_half2_kernel` |
| 7368-7442 | `awq_moe_single_token_weighted_reduce_out` |
| 7444-7448 | `fp8_e4m3_to_float` |
| 7450-7499 | `fp8_moe_w2_direct_reduce_kernel` |
| 7501-7580 | `fp8_moe_w2_direct_reduce_sm70_out` |
| 7582-7761 | `awq_moe_single_token_sm70_out` |
| 7763-7946 | `awq_moe_gemm_sm70_out_impl` |
| 7948-7957 | `awq_moe_gemm_sm70_out` |
| 7959-7967 | `awq_moe_gemm_sm70_per_expert_dispatch_out` |
| 7969-8013 | `awq_moe_indexed_dense_w13_sm70_out` (dropped, TP4 only) |
| 8030-8078 | `awq_moe_dense_stage_sm70_out` |
| 8224-8254 | `awq_moe_build_active_expert_segments_kernel` |
| 8335-8411 | `awq_moe_active_dense_stage_sm70_out` |
| 8415-8426 | `awq_moe_lower_bound_source_row` |
| 8428-8448 | `awq_moe_chunk_ranges_kernel` |
| 8450-8458 | `awq_moe_prefix_chunk_offsets_kernel` |
| 8460-8477 | `awq_moe_fill_chunk_indices_kernel` |
| 8479-8504 | `awq_moe_chunk_weighted_reduce_kernel` |
| 8508-8676 | `awq_moe_chunked_w2_sm70_out` |
| 8678-8721 | `awq_moe_single_token_dense_stage_sm70_out` |
| 8723-8764 | `awq_moe_single_token_indexed_dense_stage_sm70_out` |
| 8766-8860 | `awq_moe_single_token_dense_w13_sm70_out` |
| 8862-8957 | `awq_moe_single_token_indexed_dense_w13_sm70_out` |
| 8959-9067 | `awq_moe_single_token_compact_dense_w13_sm70_out` |
| 9069-9270 | `fp8_moe_gemm_sm70_out_impl` |
| 9272-9282 | `fp8_moe_gemm_sm70_out` |
| 9284-9293 | `fp8_moe_gemm_sm70_per_expert_dispatch_out` |
| 9295-9345 | `fp8_moe_dense_stage_sm70_out` |
| 9570-9709 | `nvfp4_moe_gemm_sm70_out_impl` |
| 9711-9756 | `nvfp4_moe_indexed_dense_stage_sm70_out_impl` (dropped, TP4 only) |
| 9758-9766 | `nvfp4_moe_indexed_dense_stage_sm70_out` (dropped, TP4 only) |
| 9768-9776 | `nvfp4_moe_indexed_fused_swiglu_sm70_out` (dropped, TP4 only) |
| 9778-9858 | `nvfp4_moe_dense_stage_sm70_out` |
| 9979-10024 | `fp8_moe_single_token_dense_stage_sm70_out` |
| 10026-10069 | `fp8_moe_single_token_indexed_dense_stage_sm70_out` |
| 10071-10166 | `fp8_moe_single_token_dense_w13_sm70_out` |
| 10168-10264 | `fp8_moe_single_token_indexed_dense_w13_sm70_out` |
| 10266-10376 | `fp8_moe_single_token_compact_dense_w13_sm70_out` |
| 10378-10707 | `fp8_moe_single_token_sm70_out` |

**`ops/tm_awq_sm70.cu`** (24 definitions)

| source lines | definition |
|---|---|
| 40-41 | `unpack_awq_gemm` |
| 898-910 | `validate_awq_inputs` |
| 912-927 | `validate_uint4_inputs` |
| 2229-2229 | `kAwqPrefillDequantThreads` |
| 2230-2230 | `kAwqQuantValuesPerWord` |
| 2231-2231 | `kAwqOutputColumnsPerTile` |
| 2233-2237 | `awq_prefill_physical_nibble` |
| 2239-2272 | `awq_sm70_dequantize_kernel` |
| 2274-2316 | `awq_sm70_dequantize_out` |
| 2428-2439 | `pack_awq_compact_source_kernel` |
| 2441-2452 | `compact_awq_stats_kernel` |
| 3327-3520 | `awq_sm70_prepare_impl` |
| 3522-3529 | `awq_sm70_prepare` |
| 3531-3536 | `awq_sm70_prepare_compact` |
| 3538-3677 | `uint4_sm70_prepare` |
| 4063-4164 | `awq_gemm_sm70_out` |
| 4166-4172 | `awq_gemm_sm70_out` |
| 6041-6051 | `awq_gemm_sm70` |
| 6186-6193 | `awq_sm70_prepare` |
| 6195-6200 | `awq_sm70_prepare_compact` |
| 6202-6207 | `awq_sm70_dequantize_out` |
| 6209-6216 | `uint4_sm70_prepare` |
| 6253-6258 | `awq_gemm_sm70` |
| 6269-6275 | `awq_gemm_sm70_out` |

Not carried: lm_head top-1/top-20, rerank, sampler and draft-vocab code;
GGUF; GLM kernels; MXFP4 dense and MoE; the raw NVFP4 GEMVs;
`awq_gemm_sm70_out_tile_reduce`; `fp8_moe_single_token_router_sm70_out`; the
global `silu_and_mul`; the top-1/top-20 epilogues.

Adaptations:
- `ops/tm_ops_common_sm70.cuh`: the source include block with `tm_config.h`
  for `sm70_policy.h`; `custom_all_reduce.cuh` and `<cutlass/half.h>`
  dropped.
- `ops/tm_f16_sm70.cu`: `silu_and_mul_interleaved` is in `vllm_sm70`.
- Every `ops/tm_*_sm70.cu`: `TORCH_LIBRARY_FRAGMENT(_sm70_C)` with the source
  schemas minus `str? native_policy=None`, CUDA impls; AWQ ops only under
  `VLLM_SM70_TM_AWQ`. `nvfp4_sm70_prepare` defaults `group_size=16,
  interleave_gated_silu=False`; `nvfp4_gemm_sm70_out` defaults
  `gated_silu=False`.
- `ops/tm_moe_sm70.cu`: the `#if defined(ENABLE_SM70_TURBOMIND)` wrapper is
  gone. Added `exact_inkling2_prefill_shape` and
  `sm70_inkling_tm_grouped_prefill_enabled()`: Inkling 2 W13/W2 banks
  (128 experts, (k 2304, n 1152) or (k 576, n 2304), more than 64 rows) run
  one grouped `nvfp4_moe_gemm_sm70_out_impl` launch; knob
  `inkling_tm_grouped_prefill` in `tm_config.h`.
- Comments edited in every rewritten file.

### Flint NVFP4 M<=2 GEMV (`ops/nvfp4_tm_gemv_sm70.cu`)

New: original to vllm-sm70.

### GGUF decode (`ops/gguf_dmv13_core.cuh`, `ops/gguf_tmq_moe_sm70.cu`, `ops/gguf_tmq_dense_sm70.cu`)

- `ops/gguf_dmv13_core.cuh` (rewritten): kept `mma`, `lop_or`, `h2`, `u32`,
  `word`, `Ld`, `load`, `decode` and `body6` for the Q4_K and Q6_K formats
  only. Deleted the Q5_K, LUT4, Q8 and IQ2/IQ3 paths, the lookup tables,
  `dense_mv` and its split-K, argmax, gate and pair epilogues, `ab_row`,
  `launch` and `run`. Scales: `load` reads the 16 raw scale bytes of the
  256-weight block (and the Q6_K fp16 `d`) instead of a precomputed fp16
  scale plane; `decode` takes the half-block index and builds the step
  coefficients (Q4_K `fp16(d * sc)`, `fp16(-dmin * mn)`; Q6_K
  `fp16(d * sc)`). `body6` takes a group range `[g0, g1)` and the group
  count `G`, and no lookup table or `on` flag. Namespace `gguf_tmq`
  instead of an anonymous one. New: `PlaneOff`, `plane_offsets`,
  `make_seg`, `acc_slot` and `fmt_of`.
- `ops/gguf_tmq_moe_sm70.cu` (rewritten): `moe_gu` and `moe_down2` kept,
  for Q4_K and Q6_K, reading gate, up and down planes from one uint8 run
  per expert. `moe_gu` lost the Q8_1 output and lookup-table paths.
  `moe_down2` loops over every 128-weight group of K (source: at most two).
  Deleted `moe_down`, `quantize_q8_warp` and `gguf_moe_gate_up_sm70_out`.
  New: the launchers `gguf_tmq_moe_gate_up_sm70_out` and
  `gguf_tmq_moe_down_sm70_out` (fixed launch configuration, argument
  checks) and their `_sm70_C` registration.
- `ops/gguf_tmq_dense_sm70.cu` (rewritten from the source's `dense_mv` and
  `launch` in `gguf_dmv13_core.cuh`): one weight per launch, Q4_K or Q6_K
  planes. Kept the K split across CTAs with the last CTA of a tile adding
  the partials in order, and the shared-memory sizing. Deleted segments,
  mixed formats, the `ab_row`, pair, gate and argmax epilogues and the
  dynamic shared-memory attribute. New: the launcher
  `gguf_tmq_dense_sm70_out` (two fixed warp layouts, argument checks), its
  `_sm70_C` registration, and output into a column slice (`ldo`).
- `vllm_sm70/ops/gguf_tmq.py`: new.

### Python (`vllm_sm70/ops/tm.py`)

From `vllm/_sm70/{auxiliary,linear,moe}.py`: `native_policy` and
`call_native` removed, `_C::` -> `_sm70_C::`, `hasattr(torch.ops._C, x)` ->
`has_op(x)`; the prepare fakes create `meta` on CPU. The
`nvfp4_tm_gemv_*` functions are new.

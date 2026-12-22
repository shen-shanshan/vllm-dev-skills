### Motivation

`docker/Dockerfile.rocm` pins `AMD_KERNELS_TAG` to `v20261219.04+092b402`. This PR moves the pin to the latest tag `v20261222.00+e6a4e44` (`Inferact/amd-kernels@e6a4e44`), which brings in 6 merged PRs: Ergo TEP decode at 193-576 rows, grouped FP8 KV verification up to 256 requests, a faster fused EP8 MXFP4 ReLU² MoE dispatch, an FP8 shared expert in the 128-row fused EP8 tier, and optional EPLB placement in the sqrt-softplus top-k routers.

The router EPLB entry (`Inferact/amd-kernels#52`) is what `#75197` needs, and `#75879` (bump to `v20261219.08+20e909d`) is a strict subset of this bump, so it can be closed in favor of this PR.

### Modifications

- `docker/Dockerfile.rocm`: bump `ARG AMD_KERNELS_TAG` from `v20261219.04+092b402` to `v20261222.00+e6a4e44`.

No other file pins the `amd-kernels` version (`git grep` for `092b402` / `v20261219` finds nothing else).

### Result

Verified on commit `3db788d04e` (base `upstream/main` `fe734e6578`):

- The tag exists on `Inferact/amd-kernels` (`refs/tags/v20261222.00+e6a4e44` -> `e6a4e44d1355ad0f58866941f5cac9479d4c1ae6`) and installs cleanly with the Dockerfile's install command:
  ```console
  pip install --no-cache-dir --no-deps --target /tmp/akr-check \
      "amd-kernels @ git+https://github.com/Inferact/amd-kernels.git@v20261222.00+e6a4e44"
  # amd_kernels-20261222.0+e6a4e44
  ```
- Collected every `amd_kernels` import and module-alias attribute lookup across `vllm/` and `tests/` (AST scan) plus the Ergo dynamic route entry table (`akr_glue._ENTRIES`), and imported each against both the current pin and the new tag (real `torch` / `flydsl` / `aiter` from the ROCm venv; a negative control with a non-existent symbol fails as expected):

  | Source | `amd_kernels` refs | Resolve at `v20261219.04+092b402` (current) | Resolve at `v20261222.00+e6a4e44` (this PR) |
  |---|---|---|---|
  | vLLM `main` AST scan (22 files) | 99 | 99/99 | **99/99** |
  | Ergo dynamic route entry table | 48 | 48/48 | **48/48** |

- `pre-commit run --files docker/Dockerfile.rocm`: all hooks pass.

---

### Details

Changes included in `Inferact/amd-kernels` (`092b402..e6a4e44`):

- `Inferact/amd-kernels#65`: `fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8`: item dispatch without the exposed pop, GEMM2 scales a step ahead.
- `Inferact/amd-kernels#62`: Ergo TEP decode at 193-576 rows: MoE decode tier, tile rotation, boundary grid, `qkv` split-K.
- `Inferact/amd-kernels#64`: Group FP8 KV verification across up to 256 requests on gfx950.
- `Inferact/amd-kernels#63`: Document main auto-tagging and the vLLM `AMD_KERNELS_TAG` bump flow.
- `Inferact/amd-kernels#71`: `fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8`: FP8 shared expert in the 128-row tier (513-1024 tokens).
- `Inferact/amd-kernels#52`: Optional EPLB placement in the sqrt-softplus top-k routers (DSv4.1).

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

🤖 Generated with [Claude Code](https://claude.com/claude-code)

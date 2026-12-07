# AMD performance disclaimer

AMD-authored performance posts on the vLLM blog end with a `## Disclaimer` (or `## Disclaimers`) section. Use it for every AMD-authored post that reports performance numbers, placed after Acknowledgements (and after any appendix). It comes in two forms, both taken from published posts; follow them closely and fill in the bracketed parts from the recorded test setup. Never guess hardware or software versions: take them from the test logs (`rocm-smi`, `cat /etc/os-release`, `uname -r`, `python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"`, `lscpu`), or leave a `TODO` for the user.

## Standard form

Used by `2026-02-27-rocm-attention-backend.md`, `2026-04-07-moriio-kv-connector.md` and `2026-08-23-speculative-decoding-amd-gpus.md`.

```markdown
## Disclaimer

Testing by [team, e.g. AMD AI Framework team] as of [Mon. DD, YYYY], measuring [metric, e.g. AgentX throughput and P90 interactivity] on AMD Instinct™ [MI355X] platforms.

**Hardware Configuration**

- MI355X: [CPU, e.g. 2× AMD EPYC™ 9575F 64-Core Processors] server with 8× AMD Instinct™ MI355X (288GB, 1400W) GPUs, [NPS / memory / BIOS details if known]

**Software Configuration**

[OS and kernel, e.g. Ubuntu 22.04 LTS with Linux kernel 6.8.x], ROCm [version], PyTorch [version], vLLM [version string with +g<sha>], [other libraries and commits: AITER, amd-kernels, MoRI, ...]

Server manufacturers may vary configurations, yielding different results. Performance may vary based on configuration, software, vLLM version, and the use of the latest drivers and optimizations.
```

When the numbers come from PRs or CI runs measured by different people, replace the first sentence with a provenance statement, as `2026-11-18-flydsl-monokernels.md` does: "Performance and accuracy numbers in this blog are taken from the linked vLLM pull requests …. They were measured by their authors on AMD Instinct™ MI355X (gfx950, 288 GB HBM3E) systems, with the models, software revisions, serving flags, and benchmark settings described in each PR. AgentX results use InferenceX's benchmark client with one 3,600-second run per point."

## Full legal form

Used by `2026-11-18-flydsl-monokernels.md`. Append these paragraphs verbatim after the standard form when the post links third-party content or the user asks for the full AMD legal text. Update the year and the list of third-party names in the trademark paragraph to the ones the post mentions.

```markdown
Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

Results shown are from specific test configurations and may vary based on workload, model, and system configuration.

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, AMD EPYC, AMD ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. Linux is the registered trademark of Linus Torvalds in the U.S. and other countries. PyTorch, the PyTorch logo, vLLM, and any related marks are trademarks of The Linux Foundation. Ubuntu is a registered trademark of Canonical Ltd. All other trademarks and product names referenced in this publication, including MiniMax, DeepSeek, Kimi, Muse Spark, InferenceX, and Hugging Face, are the property of their respective owners. © 2026 Advanced Micro Devices, Inc. All rights reserved.
```

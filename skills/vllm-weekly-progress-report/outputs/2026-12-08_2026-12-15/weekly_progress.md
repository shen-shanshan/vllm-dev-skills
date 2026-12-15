# Weekly Progress Report: Dec 8, 2026 - Dec 15, 2026

Owner: Shen, Shanshan. PRs created in this period: 4 (1 merged, 3 open, 0 draft). Still open from earlier weeks: 0.

| Owner | PR Link | Progress this week | Current issue / blocker | Performance evidence | Next plan |
|---|---|---|---|---|---|
| Shen, Shanshan | https://github.com/vllm-project/vllm/pull/74254 | Opened on Dec 14 with the lpt_2d EPLB policy (separate decode / prefill load objectives, incremental moves), unit tests, GSM8K and a 3600 s AgentX c512 comparison against the static S49 placement. | Waiting for review; whx-sjtu left comments. | AgentX c512 3600 s, DeepSeek-V4.1-Flash DEP8: dynamic lpt_2d matches static S49 (throughput -0.8% sync / -0.3% async, p90 interactivity +0.4%); a rearrangement after startup takes 0.09 s. | Address the review comments and push it to merge. |
| Shen, Shanshan | https://github.com/vllm-project/vllm/pull/74259 | Opened on Dec 14: the EPLB group no longer builds an unused device communicator, and synchronous rearrangement skips unchanged layers; approved by whx-sjtu. | CI is running. | DeepSeek-V4.1-Flash DEP8 with dynamic EPLB: KV cache 32.81M to 33.85M tokens (+3.2%), startup free memory back to the no-EPLB value. | Merge after CI passes. |
| Shen, Shanshan | https://github.com/vllm-project/vllm/pull/74531 | Opened on Dec 15: the DSpark draft MoE layers join EPLB on ROCm, verified with GSM8K in sync and async EPLB; approved by Fangzhou-Ai. | CI is running. | AgentX c512 decode profiles: draft MoE time per decode step -10.9% (394.4 to 351.6 us), about 0.25% of the step, so no end-to-end gain is claimed. | Merge after CI passes. |
| Shen, Shanshan | https://github.com/Inferact/amd-kernels/pull/41 | Removed the old op-entry names and call forms kept for earlier vLLM bridge PRs; approved by Fangzhou-Ai and merged on Dec 11. | None | N/A | None |

## Summary

This week focused on making dynamic EPLB on DeepSeek-V4.1-Flash DEP8 reach the static S49 placement, since InferenceX does not allow a static placement. The new lpt_2d policy (#74254) matches S49 on AgentX c512 over 3600 s (throughput -0.8% sync / -0.3% async, p90 interactivity +0.4%), and #74259 cuts EPLB's fixed overhead, giving +3.2% KV cache. #74531 lets the DSpark draft MoE layers join EPLB on ROCm (draft MoE -10.9% per decode step); it and #74259 are approved and waiting for CI. On amd-kernels, the compatibility layer for old op-entry names was removed and merged (#41). Next week: address the review on #74254 and merge the three EPLB PRs.

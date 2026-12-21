# new (687afaa) router_sqrtsoftplus_top6_e384_s5_eplb, FLYDSL_DEBUG_DUMP_ASM, from the last v_readlane to the end
v_readlane_b32 s4, v3, s57
s_waitcnt vmcnt(0)
v_cndmask_b32_e64 v2, -1, v5, s[34:35]
v_cmp_lt_i32_e32 vcc, -1, v2
s_and_b64 s[0:1], s[46:47], vcc
v_cmp_gt_i32_e32 vcc, s37, v2
s_and_b64 s[10:11], vcc, s[0:1]
s_and_saveexec_b64 s[0:1], s[10:11]
s_cbranch_execz .LBB0_3
v_mov_b32_e32 v4, s58
v_mov_b32_e32 v5, s59
v_mov_b32_e32 v3, 0
v_lshl_add_u64 v[4:5], v[2:3], 2, v[4:5]
v_mov_b32_e32 v1, 1
global_atomic_add v[4:5], v1, off
s_or_b64 exec, exec, s[0:1]
v_add_f32_e64 v1, s33, 0
v_add_f32_e32 v1, s17, v1
v_add_f32_e32 v1, s15, v1
v_add_f32_e32 v1, s5, v1
v_add_f32_e32 v1, s14, v1
v_add_f32_e32 v1, s4, v1
v_cmp_lt_f32_e32 vcc, 0, v1
v_mov_b32_e32 v3, s33
v_cndmask_b32_e64 v3, 0, v3, s[2:3]
v_cndmask_b32_e32 v1, 1.0, v1, vcc
v_mov_b32_e32 v4, s17
v_div_scale_f32 v5, s[0:1], v1, v1, s13
v_cndmask_b32_e64 v3, v3, v4, s[6:7]
v_mov_b32_e32 v4, s15
v_rcp_f32_e32 v6, v5
v_cndmask_b32_e64 v3, v3, v4, s[30:31]
v_mov_b32_e32 v4, s5
v_cndmask_b32_e64 v3, v3, v4, s[28:29]
v_mov_b32_e32 v4, s14
v_cndmask_b32_e64 v3, v3, v4, s[20:21]
v_mov_b32_e32 v4, s4
v_cndmask_b32_e64 v3, v3, v4, s[24:25]
v_fma_f32 v4, -v5, v6, 1.0
v_fmac_f32_e32 v6, v4, v6
v_div_scale_f32 v4, vcc, s13, v1, s13
v_mul_f32_e32 v7, v4, v6
v_fma_f32 v8, -v5, v7, v4
v_fmac_f32_e32 v7, v8, v6
v_fma_f32 v4, -v5, v7, v4
v_div_fmas_f32 v4, v4, v6, v7
v_div_fixup_f32 v1, v4, v1, s13
s_mul_i32 s16, s16, 6
v_mul_f32_e32 v1, v3, v1
v_add_lshl_u32 v0, s16, v0, 2
v_bfrev_b32_e32 v3, -2
s_mul_i32 s10, s12, 24
s_and_b32 s9, s9, 0xffff
s_mov_b32 s11, s51
v_cndmask_b32_e64 v0, v3, v0, s[22:23]
s_and_b32 s45, s45, 0xffff
s_mov_b32 s46, s10
s_mov_b32 s47, s51
buffer_store_dword v1, v0, s[8:11], 0 offen
buffer_store_dword v2, v0, s[44:47], 0 offen

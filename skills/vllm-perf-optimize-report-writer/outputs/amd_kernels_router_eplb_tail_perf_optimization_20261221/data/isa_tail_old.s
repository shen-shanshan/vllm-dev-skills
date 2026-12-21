# old (d9bb8c7) router_sqrtsoftplus_top6_e384_s5_eplb, FLYDSL_DEBUG_DUMP_ASM, from the last v_readlane to the end
v_readlane_b32 s24, v3, s47
s_mul_i32 s30, s16, 0x9e3779b9
s_waitcnt vmcnt(0)
v_cmp_lt_i32_e64 s[6:7], 0, v19
v_ashrrev_i32_e32 v2, 31, v19
s_and_b64 s[6:7], s[6:7], s[36:37]
v_cndmask_b32_e64 v5, 0, v2, s[6:7]
v_cndmask_b32_e64 v4, 1, v19, s[6:7]
v_cmp_ne_u32_e64 s[10:11], 0, v5
s_and_saveexec_b64 s[20:21], s[10:11]
s_xor_b64 s[22:23], exec, s[20:21]
s_cbranch_execz .LBB0_3
v_ashrrev_i32_e32 v2, 31, v5
v_mov_b32_e32 v3, v2
v_lshl_add_u64 v[4:5], v[4:5], 0, v[2:3]
v_xor_b32_e32 v10, v5, v2
v_xor_b32_e32 v11, v4, v2
v_cvt_f32_u32_e32 v2, v11
v_cvt_f32_u32_e32 v3, v10
v_sub_co_u32_e64 v12, s[10:11], 0, v11
v_mov_b32_e32 v7, 0
v_fmac_f32_e32 v2, 0x4f800000, v3
v_rcp_f32_e32 v2, v2
v_subb_co_u32_e64 v13, s[10:11], 0, v10, s[10:11]
v_mul_f32_e32 v2, 0x5f7ffffc, v2
v_mul_f32_e32 v3, 0x2f800000, v2
v_trunc_f32_e32 v3, v3
v_fmamk_f32 v2, v3, 0xcf800000, v2
v_cvt_u32_f32_e32 v8, v3
v_cvt_u32_f32_e32 v9, v2
v_mul_lo_u32 v4, v12, v8
v_mul_lo_u32 v5, v13, v9
v_mad_u64_u32 v[2:3], s[10:11], v12, v9, 0
v_add3_u32 v14, v3, v4, v5
v_mad_u64_u32 v[4:5], s[10:11], v9, v14, 0
v_mul_hi_u32 v6, v9, v2
v_lshl_add_u64 v[4:5], v[6:7], 0, v[4:5]
v_mad_u64_u32 v[2:3], s[10:11], v8, v2, 0
v_add_co_u32_e64 v2, s[10:11], v4, v2
s_nop 1
v_addc_co_u32_e64 v6, s[10:11], v5, v3, s[10:11]
v_mad_u64_u32 v[2:3], s[20:21], v8, v14, 0
s_nop 0
v_addc_co_u32_e64 v3, s[10:11], 0, v3, s[10:11]
v_lshl_add_u64 v[2:3], v[6:7], 0, v[2:3]
v_add_co_u32_e64 v14, s[10:11], v9, v2
s_nop 1
v_addc_co_u32_e64 v15, s[10:11], v8, v3, s[10:11]
v_mad_u64_u32 v[2:3], s[10:11], v12, v14, 0
v_mul_lo_u32 v6, v12, v15
v_mul_lo_u32 v8, v13, v14
v_add3_u32 v12, v3, v6, v8
v_mad_u64_u32 v[8:9], s[10:11], v14, v12, 0
v_mul_hi_u32 v6, v14, v2
v_mad_u64_u32 v[4:5], s[10:11], v15, v2, 0
v_lshl_add_u64 v[2:3], v[6:7], 0, v[8:9]
v_add_co_u32_e64 v2, s[10:11], v2, v4
s_nop 1
v_addc_co_u32_e64 v6, s[10:11], v3, v5, s[10:11]
v_mad_u64_u32 v[2:3], s[20:21], v15, v12, 0
s_nop 0
v_addc_co_u32_e64 v3, s[10:11], 0, v3, s[10:11]
v_lshl_add_u64 v[2:3], v[6:7], 0, v[2:3]
v_add_co_u32_e64 v4, s[10:11], v14, v2
s_nop 1
v_addc_co_u32_e64 v8, s[10:11], v15, v3, s[10:11]
s_add_u32 s10, s30, 0
s_addc_u32 s11, 0, 0
s_xor_b64 s[34:35], s[10:11], 0
v_mad_u64_u32 v[2:3], s[10:11], s34, v8, 0
v_mul_hi_u32 v6, s34, v4
v_lshl_add_u64 v[2:3], v[6:7], 0, v[2:3]
v_mad_u64_u32 v[4:5], s[10:11], s35, v4, 0
v_add_co_u32_e64 v2, s[10:11], v2, v4
s_nop 1
v_addc_co_u32_e64 v6, s[10:11], v3, v5, s[10:11]
v_mad_u64_u32 v[2:3], s[20:21], s35, v8, 0
s_nop 0
v_addc_co_u32_e64 v3, s[10:11], 0, v3, s[10:11]
v_lshl_add_u64 v[2:3], v[6:7], 0, v[2:3]
v_mul_lo_u32 v4, v10, v2
v_mul_lo_u32 v5, v11, v3
v_mad_u64_u32 v[2:3], s[10:11], v11, v2, 0
v_add3_u32 v3, v3, v5, v4
v_sub_u32_e32 v4, s35, v3
v_sub_co_u32_e64 v2, s[10:11], s34, v2
s_nop 1
v_subb_co_u32_e64 v4, s[20:21], v4, v10, s[10:11]
v_sub_co_u32_e64 v5, s[20:21], v2, v11
s_nop 1
v_subbrev_co_u32_e64 v4, s[20:21], 0, v4, s[20:21]
v_cmp_ge_u32_e64 s[20:21], v4, v10
s_nop 1
v_cndmask_b32_e64 v6, 0, -1, s[20:21]
v_cmp_ge_u32_e64 s[20:21], v5, v11
s_nop 1
v_cndmask_b32_e64 v7, 0, -1, s[20:21]
v_cmp_eq_u32_e64 s[20:21], v4, v10
s_nop 1
v_cndmask_b32_e64 v4, v6, v7, s[20:21]
v_mov_b32_e32 v7, s35
v_subb_co_u32_e64 v3, s[10:11], v7, v3, s[10:11]
v_cmp_ge_u32_e64 s[10:11], v3, v10
v_sub_co_u32_e64 v6, s[20:21], v5, v11
s_nop 0
v_cndmask_b32_e64 v7, 0, -1, s[10:11]
v_cmp_ge_u32_e64 s[10:11], v2, v11
s_nop 1
v_cndmask_b32_e64 v8, 0, -1, s[10:11]
v_cmp_eq_u32_e64 s[10:11], v3, v10
s_nop 1
v_cndmask_b32_e64 v3, v7, v8, s[10:11]
v_cmp_ne_u32_e64 s[10:11], 0, v4
s_nop 1
v_cndmask_b32_e64 v4, v5, v6, s[10:11]
v_cmp_ne_u32_e64 s[10:11], 0, v3
s_nop 1
v_cndmask_b32_e64 v2, v2, v4, s[10:11]
v_subrev_co_u32_e64 v2, s[10:11], 0, v2
s_andn2_saveexec_b64 s[20:21], s[22:23]
s_cbranch_execz .LBB0_5
v_cvt_f32_u32_e32 v2, v4
v_sub_u32_e32 v3, 0, v4
v_rcp_iflag_f32_e32 v2, v2
s_nop 0
v_mul_f32_e32 v2, 0x4f7ffffe, v2
v_cvt_u32_f32_e32 v2, v2
v_mul_lo_u32 v3, v3, v2
v_mul_hi_u32 v3, v2, v3
v_add_u32_e32 v2, v2, v3
v_mul_hi_u32 v2, s30, v2
v_mul_lo_u32 v2, v2, v4
v_sub_u32_e32 v2, s30, v2
v_sub_u32_e32 v3, v2, v4
v_cmp_ge_u32_e64 s[10:11], v2, v4
s_nop 1
v_cndmask_b32_e64 v2, v2, v3, s[10:11]
v_sub_u32_e32 v3, v2, v4
v_cmp_ge_u32_e64 s[10:11], v2, v4
s_nop 1
v_cndmask_b32_e64 v2, v2, v3, s[10:11]
s_or_b64 exec, exec, s[20:21]
s_load_dwordx2 s[10:11], s[0:1], 0x58
s_mov_b32 s47, 0x27000
s_and_b32 s53, s53, 0xffff
s_mov_b32 s54, 1
s_mov_b32 s55, s47
s_waitcnt lgkmcnt(0)
v_mul_lo_u32 v1, v1, s10
s_and_b32 s45, s45, 0xffff
s_mul_i32 s46, s10, 0xc00
buffer_load_ubyte v3, off, s[52:55], 0
v_add_lshl_u32 v1, v1, v2, 3
buffer_load_dword v1, v1, s[44:47], 0 offen
s_waitcnt vmcnt(1)
v_readfirstlane_b32 s0, v3
s_cmp_lg_u32 s0, 0
s_waitcnt vmcnt(0)
v_cndmask_b32_e64 v2, -1, v1, s[6:7]
s_cselect_b64 s[20:21], -1, 0
v_cmp_lt_i32_e64 s[0:1], -1, v2
s_and_b64 s[6:7], s[20:21], s[0:1]
v_cmp_gt_i32_e64 s[0:1], s11, v2
s_and_b64 s[6:7], s[0:1], s[6:7]
s_and_saveexec_b64 s[0:1], s[6:7]
s_cbranch_execz .LBB0_7
v_mov_b32_e32 v4, s50
v_mov_b32_e32 v5, s51
v_mov_b32_e32 v3, 0
v_lshl_add_u64 v[4:5], v[2:3], 2, v[4:5]
v_mov_b32_e32 v1, 1
global_atomic_add v[4:5], v1, off
s_or_b64 exec, exec, s[0:1]
v_add_f32_e64 v1, s39, 0
v_add_f32_e32 v1, s33, v1
v_add_f32_e32 v1, s38, v1
v_add_f32_e32 v1, s17, v1
v_add_f32_e32 v1, s25, v1
v_mov_b32_e32 v3, s39
v_add_f32_e32 v1, s24, v1
v_cndmask_b32_e32 v3, 0, v3, vcc
v_cmp_lt_f32_e32 vcc, 0, v1
v_mov_b32_e32 v4, s33
v_cndmask_b32_e64 v3, v3, v4, s[2:3]
v_cndmask_b32_e32 v1, 1.0, v1, vcc
v_div_scale_f32 v5, s[0:1], v1, v1, s13
v_mov_b32_e32 v4, s38
v_rcp_f32_e32 v6, v5
v_cndmask_b32_e64 v3, v3, v4, s[4:5]
v_mov_b32_e32 v4, s17
v_cndmask_b32_e64 v3, v3, v4, s[28:29]
v_mov_b32_e32 v4, s25
v_cndmask_b32_e64 v3, v3, v4, s[14:15]
v_mov_b32_e32 v4, s24
v_cndmask_b32_e64 v3, v3, v4, s[18:19]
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
s_mov_b32 s11, s47
v_cndmask_b32_e64 v0, v3, v0, s[26:27]
s_and_b32 s41, s41, 0xffff
s_mov_b32 s42, s10
s_mov_b32 s43, s47
buffer_store_dword v1, v0, s[8:11], 0 offen
buffer_store_dword v2, v0, s[40:43], 0 offen

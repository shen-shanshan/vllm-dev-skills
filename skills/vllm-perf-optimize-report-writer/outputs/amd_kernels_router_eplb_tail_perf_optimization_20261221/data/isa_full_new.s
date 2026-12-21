	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx950"
	.amdhsa_code_object_version 6
	.text
	.globl	router_sqrtsoftplus_top6_e384_s5_eplb
	.p2align	8
	.type	router_sqrtsoftplus_top6_e384_s5_eplb,@function
router_sqrtsoftplus_top6_e384_s5_eplb:
	s_load_dwordx2 s[2:3], s[0:1], 0x0
	s_load_dwordx8 s[4:11], s[0:1], 0x8
	s_load_dwordx4 s[12:15], s[0:1], 0x28
	s_waitcnt lgkmcnt(0)
	s_branch .LBB0_0
	.p2align	8
.LBB0_0:
	s_cmp_ge_i32 s16, s12
	s_cbranch_scc1 .LBB0_4
	s_mov_b64 s[48:49], s[2:3]
	s_mul_i32 s2, s16, 0x180
	v_mad_u32_u24 v1, v0, 6, s2
	s_mul_i32 s2, s12, 0x180
	v_lshlrev_b32_e32 v26, 2, v1
	v_add_u32_e32 v1, s2, v1
	s_mul_i32 s50, s12, 0x1e00
	s_and_b32 s49, s49, 0xffff
	s_mov_b32 s51, 0x27000
	v_lshlrev_b32_e32 v27, 2, v1
	v_add_u32_e32 v1, s2, v1
	buffer_load_dwordx4 v[6:9], v26, s[48:51], 0 offen
	buffer_load_dwordx4 v[10:13], v27, s[48:51], 0 offen
	v_lshlrev_b32_e32 v28, 2, v1
	v_add_u32_e32 v1, s2, v1
	buffer_load_dwordx4 v[14:17], v28, s[48:51], 0 offen
	v_lshlrev_b32_e32 v29, 2, v1
	buffer_load_dwordx4 v[18:21], v29, s[48:51], 0 offen
	v_add_lshl_u32 v1, v1, s2, 2
	buffer_load_dwordx4 v[22:25], v1, s[48:51], 0 offen
	s_load_dwordx2 s[20:21], s[0:1], 0x48
	s_load_dwordx4 s[56:59], s[0:1], 0x38
	s_mov_b32 s22, 1
	s_mov_b32 s23, s51
	s_and_b32 s5, s5, 0xffff
	s_waitcnt lgkmcnt(0)
	s_and_b32 s21, s21, 0xffff
	buffer_load_ubyte v33, off, s[20:23], 0
	s_movk_i32 s6, 0x600
	v_mul_u32_u24_e32 v30, 24, v0
	s_mov_b32 s7, s51
	buffer_load_dwordx2 v[40:41], v26, s[48:51], 0 offen offset:16
	buffer_load_dwordx2 v[42:43], v27, s[48:51], 0 offen offset:16
	buffer_load_dwordx2 v[44:45], v28, s[48:51], 0 offen offset:16
	buffer_load_dwordx2 v[46:47], v29, s[48:51], 0 offen offset:16
	buffer_load_dwordx2 v[48:49], v1, s[48:51], 0 offen offset:16
	buffer_load_dwordx4 v[2:5], v30, s[4:7], 0 offen
	buffer_load_dwordx2 v[38:39], v30, s[4:7], 0 offen offset:16
	s_mov_b64 s[44:45], s[10:11]
	s_mov_b32 s10, 0x3fb8aa3b
	s_mov_b32 s11, 0x41a00000
	s_mov_b32 s19, 0x800000
	s_and_b32 s49, s57, 0xffff
	s_mov_b64 s[52:53], s[14:15]
	s_mov_b32 s15, 0x3f317217
	s_mov_b32 s18, 0x7f800000
	v_mov_b32_e32 v37, 0x41b17218
	s_mov_b32 s14, 0xf800000
	v_mul_u32_u24_e32 v34, 48, v0
	s_movk_i32 s50, 0xc00
	s_mov_b32 s48, s56
	buffer_load_dwordx3 v[30:32], v34, s[48:51], 0 offen
	buffer_load_dwordx3 v[26:28], v34, s[48:51], 0 offen offset:16
	v_mov_b32_e32 v50, 0x260
	buffer_load_dwordx3 v[34:36], v34, s[48:51], 0 offen offset:32
	v_cmp_eq_u32_e64 s[30:31], 2, v0
	s_movk_i32 s17, 0x180
	s_mov_b32 s55, s51
	s_waitcnt vmcnt(14)
	v_pk_add_f32 v[8:9], v[8:9], v[12:13]
	v_pk_add_f32 v[6:7], v[6:7], v[10:11]
	s_waitcnt vmcnt(13)
	v_pk_add_f32 v[8:9], v[8:9], v[16:17]
	v_pk_add_f32 v[6:7], v[6:7], v[14:15]
	s_waitcnt vmcnt(12)
	v_pk_add_f32 v[8:9], v[8:9], v[20:21]
	v_pk_add_f32 v[6:7], v[6:7], v[18:19]
	s_waitcnt vmcnt(11)
	v_pk_add_f32 v[8:9], v[8:9], v[24:25]
	v_pk_mul_f32 v[12:13], v[8:9], s[10:11] op_sel_hi:[1,0]
	v_exp_f32_e32 v12, v12
	v_exp_f32_e32 v13, v13
	v_pk_add_f32 v[6:7], v[6:7], v[22:23]
	v_pk_mul_f32 v[10:11], v[6:7], s[10:11] op_sel_hi:[1,0]
	v_exp_f32_e32 v10, v10
	v_pk_add_f32 v[12:13], v[12:13], 1.0 op_sel_hi:[1,0]
	s_waitcnt vmcnt(10)
	v_readfirstlane_b32 s2, v33
	v_cmp_gt_f32_e32 vcc, s19, v13
	s_cmp_lg_u32 s2, 0
	v_cmp_gt_f32_e64 s[2:3], s19, v12
	v_cndmask_b32_e64 v1, 0, 32, vcc
	v_ldexp_f32 v1, v13, v1
	v_cndmask_b32_e64 v16, 0, 32, s[2:3]
	v_ldexp_f32 v12, v12, v16
	v_log_f32_e32 v1, v1
	v_log_f32_e32 v12, v12
	v_cndmask_b32_e32 v13, 0, v37, vcc
	v_cndmask_b32_e64 v16, 0, v37, s[2:3]
	v_mul_f32_e32 v17, 0x3f317217, v1
	v_mul_f32_e32 v20, 0x3f317217, v12
	v_fma_f32 v21, v1, s15, -v17
	v_fma_f32 v24, v12, s15, -v20
	v_fmac_f32_e32 v21, 0x3377d1cf, v1
	v_fmac_f32_e32 v24, 0x3377d1cf, v12
	v_add_f32_e32 v17, v17, v21
	v_cmp_lt_f32_e64 vcc, |v1|, s18
	v_add_f32_e32 v20, v20, v24
	v_exp_f32_e32 v11, v11
	v_cndmask_b32_e32 v1, v1, v17, vcc
	v_cmp_lt_f32_e64 vcc, |v12|, s18
	v_sub_f32_e32 v1, v1, v13
	v_pk_add_f32 v[10:11], v[10:11], 1.0 op_sel_hi:[1,0]
	v_cndmask_b32_e32 v12, v12, v20, vcc
	v_sub_f32_e32 v12, v12, v16
	v_cmp_lt_f32_e32 vcc, s11, v8
	s_cselect_b64 s[46:47], -1, 0
	s_and_b32 s53, s53, 0xffff
	v_cndmask_b32_e32 v8, v12, v8, vcc
	v_cmp_lt_f32_e32 vcc, s11, v9
	v_mul_f32_e32 v12, 0x4f800000, v8
	v_cmp_gt_f32_e64 s[2:3], s14, v8
	v_cndmask_b32_e32 v1, v1, v9, vcc
	v_mul_f32_e32 v9, 0x4f800000, v1
	v_cmp_gt_f32_e32 vcc, s14, v1
	v_cndmask_b32_e64 v8, v8, v12, s[2:3]
	v_sqrt_f32_e32 v12, v8
	v_cndmask_b32_e32 v1, v1, v9, vcc
	v_sqrt_f32_e32 v9, v1
	v_add_u32_e32 v17, -1, v12
	v_fma_f32 v25, -v17, v12, v8
	v_add_u32_e32 v13, -1, v9
	v_fma_f32 v21, -v13, v9, v1
	v_add_u32_e32 v16, 1, v9
	v_cmp_ge_f32_e64 s[4:5], 0, v21
	v_add_u32_e32 v20, 1, v12
	v_fma_f32 v24, -v16, v9, v1
	v_cndmask_b32_e64 v9, v9, v13, s[4:5]
	v_cmp_ge_f32_e64 s[4:5], 0, v25
	s_waitcnt vmcnt(1)
	v_fma_f32 v27, -v20, v12, v8
	v_cndmask_b32_e64 v12, v12, v17, s[4:5]
	v_cmp_lt_f32_e64 s[4:5], 0, v24
	s_nop 1
	v_cndmask_b32_e64 v9, v9, v16, s[4:5]
	v_cmp_lt_f32_e64 s[4:5], 0, v27
	v_mul_f32_e32 v13, 0x37800000, v9
	v_cndmask_b32_e32 v9, v9, v13, vcc
	v_cndmask_b32_e64 v12, v12, v20, s[4:5]
	v_mul_f32_e32 v16, 0x37800000, v12
	v_cmp_class_f32_e32 vcc, v1, v50
	s_nop 1
	v_cndmask_b32_e32 v9, v9, v1, vcc
	v_cndmask_b32_e64 v1, v12, v16, s[2:3]
	v_pk_add_f32 v[12:13], v[40:41], v[42:43]
	v_pk_add_f32 v[12:13], v[12:13], v[44:45]
	v_pk_add_f32 v[12:13], v[12:13], v[46:47]
	v_pk_add_f32 v[12:13], v[12:13], v[48:49]
	v_pk_mul_f32 v[16:17], v[12:13], s[10:11] op_sel_hi:[1,0]
	v_exp_f32_e32 v16, v16
	v_exp_f32_e32 v17, v17
	v_cmp_class_f32_e32 vcc, v8, v50
	v_pk_add_f32 v[16:17], v[16:17], 1.0 op_sel_hi:[1,0]
	s_nop 0
	v_cndmask_b32_e32 v8, v1, v8, vcc
	v_cmp_gt_f32_e32 vcc, s19, v17
	v_pk_add_f32 v[8:9], v[4:5], v[8:9]
	v_mov_b32_e32 v1, 0xf149f2ca
	v_cndmask_b32_e64 v20, 0, 32, vcc
	v_ldexp_f32 v17, v17, v20
	v_log_f32_e32 v17, v17
	v_cmp_o_f32_e64 s[2:3], v8, v8
	v_cmp_lt_f32_e64 s[4:5], |v17|, s18
	s_nop 0
	v_cndmask_b32_e64 v20, v1, v8, s[2:3]
	v_cmp_o_f32_e64 s[2:3], v9, v9
	v_mul_f32_e32 v8, 0x3f317217, v17
	s_nop 0
	v_cndmask_b32_e64 v21, v1, v9, s[2:3]
	v_fma_f32 v9, v17, s15, -v8
	v_fmac_f32_e32 v9, 0x3377d1cf, v17
	v_cmp_gt_f32_e64 s[2:3], s19, v16
	v_add_f32_e32 v8, v8, v9
	v_cndmask_b32_e64 v8, v17, v8, s[4:5]
	v_cndmask_b32_e64 v9, 0, 32, s[2:3]
	v_ldexp_f32 v9, v16, v9
	v_log_f32_e32 v9, v9
	v_cndmask_b32_e32 v16, 0, v37, vcc
	v_sub_f32_e32 v8, v8, v16
	v_mul_f32_e32 v16, 0x3f317217, v9
	v_fma_f32 v17, v9, s15, -v16
	v_fmac_f32_e32 v17, 0x3377d1cf, v9
	v_add_f32_e32 v16, v16, v17
	v_cmp_lt_f32_e64 vcc, |v9|, s18
	s_nop 1
	v_cndmask_b32_e32 v9, v9, v16, vcc
	v_cmp_lt_f32_e32 vcc, s11, v13
	v_cndmask_b32_e64 v16, 0, v37, s[2:3]
	v_sub_f32_e32 v9, v9, v16
	v_cndmask_b32_e32 v8, v8, v13, vcc
	v_mul_f32_e32 v13, 0x4f800000, v8
	v_cmp_gt_f32_e32 vcc, s14, v8
	v_cmp_lt_f32_e64 s[2:3], s11, v12
	s_nop 0
	v_cndmask_b32_e32 v8, v8, v13, vcc
	v_sqrt_f32_e32 v13, v8
	v_cndmask_b32_e64 v9, v9, v12, s[2:3]
	v_add_u32_e32 v12, -1, v13
	v_fma_f32 v16, -v12, v13, v8
	v_cmp_ge_f32_e64 s[2:3], 0, v16
	v_add_u32_e32 v16, 1, v13
	s_nop 0
	v_cndmask_b32_e64 v12, v13, v12, s[2:3]
	v_fma_f32 v13, -v16, v13, v8
	v_cmp_lt_f32_e64 s[2:3], 0, v13
	s_nop 1
	v_cndmask_b32_e64 v12, v12, v16, s[2:3]
	v_mul_f32_e32 v16, 0x4f800000, v9
	v_cmp_gt_f32_e64 s[2:3], s14, v9
	v_mul_f32_e32 v13, 0x37800000, v12
	s_nop 0
	v_cndmask_b32_e64 v16, v9, v16, s[2:3]
	v_sqrt_f32_e32 v17, v16
	v_cndmask_b32_e32 v9, v12, v13, vcc
	v_cmp_class_f32_e32 vcc, v8, v50
	s_nop 1
	v_cndmask_b32_e32 v9, v9, v8, vcc
	v_add_u32_e32 v8, -1, v17
	v_fma_f32 v12, -v8, v17, v16
	v_cmp_ge_f32_e32 vcc, 0, v12
	v_add_u32_e32 v12, 1, v17
	v_fma_f32 v13, -v12, v17, v16
	v_cndmask_b32_e32 v8, v17, v8, vcc
	v_cmp_lt_f32_e32 vcc, 0, v13
	s_nop 1
	v_cndmask_b32_e32 v8, v8, v12, vcc
	v_mul_f32_e32 v12, 0x37800000, v8
	v_cndmask_b32_e64 v8, v8, v12, s[2:3]
	v_cmp_class_f32_e32 vcc, v16, v50
	s_nop 1
	v_cndmask_b32_e32 v8, v8, v16, vcc
	v_cmp_gt_f32_e32 vcc, s19, v11
	v_pk_add_f32 v[8:9], v[38:39], v[8:9]
	v_cmp_o_f32_e64 s[2:3], v8, v8
	v_cndmask_b32_e64 v12, 0, 32, vcc
	v_ldexp_f32 v11, v11, v12
	v_log_f32_e32 v11, v11
	v_cndmask_b32_e64 v8, v1, v8, s[2:3]
	v_cmp_o_f32_e64 s[2:3], v9, v9
	v_mul_f32_e32 v12, 0x3f317217, v11
	v_fma_f32 v13, v11, s15, -v12
	v_cndmask_b32_e64 v9, v1, v9, s[2:3]
	v_fmac_f32_e32 v13, 0x3377d1cf, v11
	v_cmp_gt_f32_e64 s[2:3], s19, v10
	v_add_f32_e32 v12, v12, v13
	v_cmp_lt_f32_e64 s[4:5], |v11|, s18
	v_cndmask_b32_e64 v13, 0, 32, s[2:3]
	v_ldexp_f32 v10, v10, v13
	v_log_f32_e32 v10, v10
	v_cndmask_b32_e64 v11, v11, v12, s[4:5]
	v_cndmask_b32_e32 v12, 0, v37, vcc
	v_sub_f32_e32 v11, v11, v12
	v_mul_f32_e32 v12, 0x3f317217, v10
	v_fma_f32 v13, v10, s15, -v12
	v_fmac_f32_e32 v13, 0x3377d1cf, v10
	v_add_f32_e32 v12, v12, v13
	v_cmp_lt_f32_e64 vcc, |v10|, s18
	s_nop 1
	v_cndmask_b32_e32 v10, v10, v12, vcc
	v_cmp_lt_f32_e32 vcc, s11, v7
	v_cndmask_b32_e64 v12, 0, v37, s[2:3]
	v_sub_f32_e32 v10, v10, v12
	v_cndmask_b32_e32 v7, v11, v7, vcc
	v_mul_f32_e32 v11, 0x4f800000, v7
	v_cmp_gt_f32_e32 vcc, s14, v7
	v_cmp_lt_f32_e64 s[2:3], s11, v6
	s_nop 0
	v_cndmask_b32_e32 v7, v7, v11, vcc
	v_sqrt_f32_e32 v11, v7
	v_cndmask_b32_e64 v6, v10, v6, s[2:3]
	v_add_u32_e32 v10, -1, v11
	v_fma_f32 v12, -v10, v11, v7
	v_cmp_ge_f32_e64 s[2:3], 0, v12
	v_add_u32_e32 v12, 1, v11
	s_nop 0
	v_cndmask_b32_e64 v10, v11, v10, s[2:3]
	v_fma_f32 v11, -v12, v11, v7
	v_cmp_lt_f32_e64 s[2:3], 0, v11
	s_nop 1
	v_cndmask_b32_e64 v10, v10, v12, s[2:3]
	v_mul_f32_e32 v12, 0x4f800000, v6
	v_cmp_gt_f32_e64 s[2:3], s14, v6
	v_mul_f32_e32 v11, 0x37800000, v10
	v_cndmask_b32_e32 v10, v10, v11, vcc
	v_cndmask_b32_e64 v6, v6, v12, s[2:3]
	v_sqrt_f32_e32 v12, v6
	v_cmp_class_f32_e32 vcc, v7, v50
	s_nop 1
	v_cndmask_b32_e32 v7, v10, v7, vcc
	v_add_u32_e32 v10, -1, v12
	v_fma_f32 v11, -v10, v12, v6
	v_cmp_ge_f32_e32 vcc, 0, v11
	v_add_u32_e32 v11, 1, v12
	s_nop 0
	v_cndmask_b32_e32 v10, v12, v10, vcc
	v_fma_f32 v12, -v11, v12, v6
	v_cmp_lt_f32_e32 vcc, 0, v12
	s_nop 1
	v_cndmask_b32_e32 v10, v10, v11, vcc
	v_mul_f32_e32 v11, 0x37800000, v10
	v_cndmask_b32_e64 v10, v10, v11, s[2:3]
	v_cmp_class_f32_e32 vcc, v6, v50
	s_nop 1
	v_cndmask_b32_e32 v6, v10, v6, vcc
	v_pk_add_f32 v[6:7], v[2:3], v[6:7]
	v_cmp_o_f32_e32 vcc, v6, v6
	s_nop 1
	v_cndmask_b32_e32 v10, v1, v6, vcc
	v_cmp_o_f32_e32 vcc, v7, v7
	s_nop 1
	v_cndmask_b32_e32 v1, v1, v7, vcc
	v_cmp_gt_f32_e32 vcc, v1, v10
	s_nop 1
	v_cndmask_b32_e32 v6, v10, v1, vcc
	v_cndmask_b32_e64 v7, 0, 1, vcc
	v_cmp_gt_f32_e32 vcc, v20, v6
	s_nop 1
	v_cndmask_b32_e32 v6, v6, v20, vcc
	v_cndmask_b32_e64 v7, v7, 2, vcc
	v_cmp_gt_f32_e32 vcc, v21, v6
	s_nop 1
	v_cndmask_b32_e32 v6, v6, v21, vcc
	v_cmp_gt_f32_e64 s[2:3], v8, v6
	v_cndmask_b32_e64 v7, v7, 3, vcc
	s_nop 0
	v_cndmask_b32_e64 v6, v6, v8, s[2:3]
	v_cmp_gt_f32_e32 vcc, v9, v6
	v_cmp_ngt_f32_e64 s[4:5], v9, v6
	v_cndmask_b32_e64 v7, v7, 4, s[2:3]
	v_cndmask_b32_e32 v6, v6, v9, vcc
	v_mov_b32_e32 v11, v6
	v_cndmask_b32_e64 v7, v7, 5, vcc
	v_cmp_eq_u32_e64 s[10:11], 0, v7
	v_mov_b32_dpp v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v6, v11
	s_and_b64 s[2:3], s[4:5], s[2:3]
	s_nop 0
	v_cndmask_b32_e64 v11, v6, v11, s[6:7]
	v_mov_b32_e32 v12, v11
	s_nop 1
	v_mov_b32_dpp v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v11, v12
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v12, s[6:7]
	v_mov_b32_e32 v12, v11
	s_nop 1
	v_mov_b32_dpp v12, v12 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v11, v12
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v12, s[6:7]
	v_mov_b32_e32 v12, v11
	s_nop 1
	v_mov_b32_dpp v12, v12 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v11, v12
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v12, s[6:7]
	v_mov_b32_e32 v12, v11
	s_nop 1
	v_mov_b32_dpp v12, v12 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v11, v12
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v12, s[6:7]
	v_mov_b32_e32 v12, v11
	s_nop 1
	v_mov_b32_dpp v12, v12 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v11, v12
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v12, s[6:7]
	s_nop 0
	v_readlane_b32 s6, v11, 63
	v_mov_b32_e32 v11, 0xff800000
	s_nop 0
	v_cmp_eq_f32_e64 s[6:7], s6, v6
	s_ff1_i32_b64 s6, s[6:7]
	s_min_u32 s33, s6, 64
	s_mul_i32 s6, s33, 6
	v_readlane_b32 s7, v7, s33
	s_add_i32 s28, s6, s7
	v_cmp_eq_u32_e64 s[6:7], s33, v0
	s_and_b64 s[10:11], s[6:7], s[10:11]
	v_cndmask_b32_e64 v10, v10, v11, s[10:11]
	v_cmp_eq_u32_e64 s[10:11], 1, v7
	s_and_b64 s[14:15], s[6:7], s[10:11]
	s_and_b64 s[4:5], s[6:7], s[2:3]
	v_cndmask_b32_e64 v13, v1, v11, s[14:15]
	v_cmp_eq_u32_e64 s[14:15], 2, v7
	v_cndmask_b32_e64 v8, v8, v11, s[4:5]
	s_and_b64 s[4:5], s[6:7], vcc
	v_cndmask_b32_e64 v12, v2, v3, s[10:11]
	s_and_b64 s[18:19], s[6:7], s[14:15]
	v_cndmask_b32_e64 v9, v9, v11, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v13, v10
	v_cndmask_b32_e64 v1, v12, v4, s[14:15]
	v_cndmask_b32_e64 v12, v20, v11, s[18:19]
	v_cmp_eq_u32_e64 s[18:19], 3, v7
	v_cndmask_b32_e64 v7, v10, v13, s[4:5]
	s_and_b64 s[20:21], s[6:7], s[18:19]
	v_cndmask_b32_e64 v15, 0, 1, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v12, v7
	v_cndmask_b32_e64 v14, v21, v11, s[20:21]
	v_cndmask_b32_e64 v17, v30, v32, s[10:11]
	v_cndmask_b32_e64 v7, v7, v12, s[4:5]
	v_cndmask_b32_e64 v15, v15, 2, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v14, v7
	v_cndmask_b32_e64 v17, v17, v26, s[14:15]
	v_cndmask_b32_e64 v17, v17, v28, s[18:19]
	v_cndmask_b32_e64 v7, v7, v14, s[4:5]
	v_cmp_gt_f32_e64 s[6:7], v8, v7
	v_cndmask_b32_e64 v15, v15, 3, s[4:5]
	s_waitcnt vmcnt(0)
	v_cndmask_b32_e64 v17, v17, v34, s[2:3]
	v_cndmask_b32_e64 v7, v7, v8, s[6:7]
	v_cmp_gt_f32_e64 s[4:5], v9, v7
	v_cmp_ngt_f32_e64 s[20:21], v9, v7
	v_cndmask_b32_e64 v15, v15, 4, s[6:7]
	v_cndmask_b32_e64 v7, v7, v9, s[4:5]
	v_mov_b32_e32 v19, v7
	s_and_b64 s[20:21], s[20:21], s[6:7]
	v_cndmask_b32_e64 v15, v15, 5, s[4:5]
	v_mov_b32_dpp v19, v19 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v7, v19
	v_cmp_eq_u32_e64 s[22:23], 1, v15
	v_cmp_eq_u32_e64 s[24:25], 2, v15
	v_cndmask_b32_e64 v19, v7, v19, s[6:7]
	v_mov_b32_e32 v20, v19
	v_cmp_eq_u32_e64 s[14:15], 0, v15
	v_cmp_eq_u32_e64 s[26:27], 3, v15
	v_mov_b32_dpp v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v19, v20
	v_cndmask_b32_e64 v1, v1, v5, s[18:19]
	v_cndmask_b32_e32 v17, v17, v36, vcc
	v_cndmask_b32_e64 v19, v19, v20, s[6:7]
	v_mov_b32_e32 v20, v19
	v_cndmask_b32_e64 v1, v1, v38, s[2:3]
	v_readlane_b32 s2, v17, s33
	v_mov_b32_dpp v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v19, v20
	v_mov_b32_e32 v17, s2
	v_cmp_eq_u32_e64 s[2:3], 0, v0
	v_cndmask_b32_e64 v19, v19, v20, s[6:7]
	v_mov_b32_e32 v20, v19
	v_mov_b32_e32 v18, s28
	v_cndmask_b32_e64 v18, 0, v18, s[2:3]
	v_mov_b32_dpp v20, v20 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v19, v20
	v_cndmask_b32_e64 v17, 1, v17, s[2:3]
	v_cndmask_b32_e64 v16, v2, v3, s[22:23]
	v_cndmask_b32_e64 v19, v19, v20, s[6:7]
	v_mov_b32_e32 v20, v19
	v_cndmask_b32_e64 v16, v16, v4, s[24:25]
	v_cndmask_b32_e64 v16, v16, v5, s[26:27]
	v_mov_b32_dpp v20, v20 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v19, v20
	v_cndmask_b32_e64 v16, v16, v38, s[20:21]
	s_nop 0
	v_cndmask_b32_e64 v19, v19, v20, s[6:7]
	v_mov_b32_e32 v20, v19
	s_nop 1
	v_mov_b32_dpp v20, v20 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[6:7], v19, v20
	s_nop 1
	v_cndmask_b32_e64 v19, v19, v20, s[6:7]
	s_nop 0
	v_readlane_b32 s6, v19, 63
	v_cndmask_b32_e64 v19, v30, v32, s[22:23]
	v_cndmask_b32_e64 v19, v19, v26, s[24:25]
	v_cmp_eq_f32_e64 s[6:7], s6, v7
	s_ff1_i32_b64 s6, s[6:7]
	s_min_u32 s48, s6, 64
	v_cmp_eq_u32_e64 s[10:11], s48, v0
	s_and_b64 s[14:15], s[10:11], s[14:15]
	v_cndmask_b32_e64 v19, v19, v28, s[26:27]
	v_cndmask_b32_e64 v10, v10, v11, s[14:15]
	s_and_b64 s[14:15], s[10:11], s[22:23]
	v_cndmask_b32_e64 v19, v19, v34, s[20:21]
	v_cndmask_b32_e64 v13, v13, v11, s[14:15]
	s_and_b64 s[14:15], s[10:11], s[24:25]
	s_mul_i32 s6, s48, 6
	v_readlane_b32 s7, v15, s48
	v_cndmask_b32_e64 v19, v19, v36, s[4:5]
	v_cndmask_b32_e64 v12, v12, v11, s[14:15]
	s_and_b64 s[14:15], s[10:11], s[26:27]
	s_add_i32 s18, s6, s7
	v_readlane_b32 s6, v19, s48
	v_cndmask_b32_e64 v14, v14, v11, s[14:15]
	s_and_b64 s[14:15], s[10:11], s[20:21]
	s_and_b64 s[10:11], s[10:11], s[4:5]
	v_mov_b32_e32 v19, s6
	v_cmp_eq_u32_e64 s[6:7], 1, v0
	v_cndmask_b32_e64 v15, v8, v11, s[14:15]
	v_cndmask_b32_e64 v9, v9, v11, s[10:11]
	v_mov_b32_e32 v8, s18
	v_cmp_gt_f32_e64 s[10:11], v13, v10
	v_cndmask_b32_e64 v18, v18, v8, s[6:7]
	v_cndmask_b32_e64 v17, v17, v19, s[6:7]
	v_cndmask_b32_e64 v8, v10, v13, s[10:11]
	v_cndmask_b32_e64 v19, 0, 1, s[10:11]
	v_cmp_gt_f32_e64 s[10:11], v12, v8
	s_nop 1
	v_cndmask_b32_e64 v8, v8, v12, s[10:11]
	v_cndmask_b32_e64 v19, v19, 2, s[10:11]
	v_cmp_gt_f32_e64 s[10:11], v14, v8
	s_nop 1
	v_cndmask_b32_e64 v8, v8, v14, s[10:11]
	v_cmp_gt_f32_e64 s[14:15], v15, v8
	v_cndmask_b32_e64 v19, v19, 3, s[10:11]
	s_nop 0
	v_cndmask_b32_e64 v8, v8, v15, s[14:15]
	v_cmp_gt_f32_e64 s[10:11], v9, v8
	v_cmp_ngt_f32_e64 s[18:19], v9, v8
	v_cndmask_b32_e64 v19, v19, 4, s[14:15]
	v_cndmask_b32_e64 v8, v8, v9, s[10:11]
	v_mov_b32_e32 v20, v8
	v_cndmask_b32_e64 v19, v19, 5, s[10:11]
	v_cmp_eq_u32_e64 s[22:23], 0, v19
	v_mov_b32_dpp v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v8, v20
	s_and_b64 s[18:19], s[18:19], s[14:15]
	s_nop 0
	v_cndmask_b32_e64 v20, v8, v20, s[20:21]
	v_mov_b32_e32 v21, v20
	s_nop 1
	v_mov_b32_dpp v21, v21 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v20, v21
	s_nop 1
	v_cndmask_b32_e64 v20, v20, v21, s[20:21]
	v_mov_b32_e32 v21, v20
	s_nop 1
	v_mov_b32_dpp v21, v21 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v20, v21
	s_nop 1
	v_cndmask_b32_e64 v20, v20, v21, s[20:21]
	v_mov_b32_e32 v21, v20
	s_nop 1
	v_mov_b32_dpp v21, v21 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v20, v21
	s_nop 1
	v_cndmask_b32_e64 v20, v20, v21, s[20:21]
	v_mov_b32_e32 v21, v20
	s_nop 1
	v_mov_b32_dpp v21, v21 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v20, v21
	s_nop 1
	v_cndmask_b32_e64 v20, v20, v21, s[20:21]
	v_mov_b32_e32 v21, v20
	s_nop 1
	v_mov_b32_dpp v21, v21 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v20, v21
	s_nop 1
	v_cndmask_b32_e64 v20, v20, v21, s[20:21]
	s_nop 0
	v_readlane_b32 s20, v20, 63
	s_nop 1
	v_cmp_eq_f32_e64 s[20:21], s20, v8
	s_ff1_i32_b64 s20, s[20:21]
	s_min_u32 s49, s20, 64
	s_mul_i32 s20, s49, 6
	v_readlane_b32 s21, v19, s49
	s_add_i32 s40, s20, s21
	v_cmp_eq_u32_e64 s[20:21], s49, v0
	s_and_b64 s[22:23], s[20:21], s[22:23]
	v_cndmask_b32_e64 v10, v10, v11, s[22:23]
	v_cmp_eq_u32_e64 s[22:23], 1, v19
	s_and_b64 s[24:25], s[20:21], s[22:23]
	v_cndmask_b32_e64 v13, v13, v11, s[24:25]
	v_cmp_eq_u32_e64 s[24:25], 2, v19
	v_cndmask_b32_e64 v20, v2, v3, s[22:23]
	s_and_b64 s[26:27], s[20:21], s[24:25]
	s_and_b64 s[14:15], s[20:21], s[18:19]
	v_cndmask_b32_e64 v20, v20, v4, s[24:25]
	v_cndmask_b32_e64 v12, v12, v11, s[26:27]
	v_cmp_eq_u32_e64 s[26:27], 3, v19
	v_cndmask_b32_e64 v15, v15, v11, s[14:15]
	s_and_b64 s[14:15], s[20:21], s[10:11]
	v_cndmask_b32_e64 v19, v20, v5, s[26:27]
	v_cndmask_b32_e64 v20, v9, v11, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v13, v10
	s_and_b64 s[28:29], s[20:21], s[26:27]
	v_cndmask_b32_e64 v23, v30, v32, s[22:23]
	v_cndmask_b32_e64 v9, v10, v13, s[14:15]
	v_cndmask_b32_e64 v21, 0, 1, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v12, v9
	v_cndmask_b32_e64 v14, v14, v11, s[28:29]
	v_cndmask_b32_e64 v23, v23, v26, s[24:25]
	v_cndmask_b32_e64 v9, v9, v12, s[14:15]
	v_cndmask_b32_e64 v21, v21, 2, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v14, v9
	v_cndmask_b32_e64 v23, v23, v28, s[26:27]
	v_cndmask_b32_e64 v23, v23, v34, s[18:19]
	v_cndmask_b32_e64 v9, v9, v14, s[14:15]
	v_cmp_gt_f32_e64 s[20:21], v15, v9
	v_cndmask_b32_e64 v23, v23, v36, s[10:11]
	v_cndmask_b32_e64 v19, v19, v38, s[18:19]
	v_cndmask_b32_e64 v9, v9, v15, s[20:21]
	v_readlane_b32 s18, v23, s49
	v_cndmask_b32_e64 v21, v21, 3, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v20, v9
	v_mov_b32_e32 v23, s18
	v_cmp_ngt_f32_e64 s[28:29], v20, v9
	v_cndmask_b32_e64 v9, v9, v20, s[14:15]
	v_cndmask_b32_e64 v17, v17, v23, s[30:31]
	v_mov_b32_e32 v23, s40
	v_cndmask_b32_e64 v18, v18, v23, s[30:31]
	v_mov_b32_e32 v23, v9
	v_cndmask_b32_e64 v21, v21, 4, s[20:21]
	v_cndmask_b32_e64 v21, v21, 5, s[14:15]
	v_mov_b32_dpp v23, v23 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v9, v23
	v_cmp_eq_u32_e64 s[34:35], 1, v21
	v_cmp_eq_u32_e64 s[36:37], 2, v21
	v_cndmask_b32_e64 v23, v9, v23, s[18:19]
	v_mov_b32_e32 v24, v23
	v_cmp_eq_u32_e64 s[38:39], 3, v21
	s_and_b64 s[20:21], s[28:29], s[20:21]
	v_mov_b32_dpp v24, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v23, v24
	v_cmp_eq_u32_e64 s[22:23], 0, v21
	v_cndmask_b32_e64 v22, v2, v3, s[34:35]
	v_cndmask_b32_e64 v23, v23, v24, s[18:19]
	v_mov_b32_e32 v24, v23
	v_cndmask_b32_e64 v22, v22, v4, s[36:37]
	v_cndmask_b32_e64 v22, v22, v5, s[38:39]
	v_mov_b32_dpp v24, v24 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v23, v24
	v_cndmask_b32_e64 v22, v22, v38, s[20:21]
	v_cmp_eq_u32_e64 s[28:29], 3, v0
	v_cndmask_b32_e64 v23, v23, v24, s[18:19]
	v_mov_b32_e32 v24, v23
	s_nop 1
	v_mov_b32_dpp v24, v24 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v23, v24
	s_nop 1
	v_cndmask_b32_e64 v23, v23, v24, s[18:19]
	v_mov_b32_e32 v24, v23
	s_nop 1
	v_mov_b32_dpp v24, v24 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v23, v24
	s_nop 1
	v_cndmask_b32_e64 v23, v23, v24, s[18:19]
	v_mov_b32_e32 v24, v23
	s_nop 1
	v_mov_b32_dpp v24, v24 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v23, v24
	s_nop 1
	v_cndmask_b32_e64 v23, v23, v24, s[18:19]
	s_nop 0
	v_readlane_b32 s18, v23, 63
	v_cndmask_b32_e64 v23, v30, v32, s[34:35]
	v_cndmask_b32_e64 v23, v23, v26, s[36:37]
	v_cmp_eq_f32_e64 s[18:19], s18, v9
	s_ff1_i32_b64 s18, s[18:19]
	v_cndmask_b32_e64 v23, v23, v28, s[38:39]
	s_min_u32 s50, s18, 64
	v_cndmask_b32_e64 v23, v23, v34, s[20:21]
	s_mul_i32 s18, s50, 6
	v_readlane_b32 s19, v21, s50
	v_cndmask_b32_e64 v23, v23, v36, s[14:15]
	s_add_i32 s24, s18, s19
	v_readlane_b32 s18, v23, s50
	s_nop 1
	v_mov_b32_e32 v23, s18
	v_cmp_eq_u32_e64 s[18:19], s50, v0
	s_and_b64 s[22:23], s[18:19], s[22:23]
	v_cndmask_b32_e64 v21, v10, v11, s[22:23]
	s_and_b64 s[22:23], s[18:19], s[34:35]
	v_cndmask_b32_e64 v13, v13, v11, s[22:23]
	s_and_b64 s[22:23], s[18:19], s[36:37]
	v_cndmask_b32_e64 v12, v12, v11, s[22:23]
	s_and_b64 s[22:23], s[18:19], s[38:39]
	s_and_b64 s[20:21], s[18:19], s[20:21]
	s_and_b64 s[18:19], s[18:19], s[14:15]
	v_cndmask_b32_e64 v20, v20, v11, s[18:19]
	v_mov_b32_e32 v10, s24
	v_cmp_gt_f32_e64 s[18:19], v13, v21
	v_cndmask_b32_e64 v18, v18, v10, s[28:29]
	v_cndmask_b32_e64 v17, v17, v23, s[28:29]
	v_cndmask_b32_e64 v10, v21, v13, s[18:19]
	v_cndmask_b32_e64 v23, 0, 1, s[18:19]
	v_cmp_gt_f32_e64 s[18:19], v12, v10
	v_cndmask_b32_e64 v14, v14, v11, s[22:23]
	v_cndmask_b32_e64 v15, v15, v11, s[20:21]
	v_cndmask_b32_e64 v10, v10, v12, s[18:19]
	v_cndmask_b32_e64 v23, v23, 2, s[18:19]
	v_cmp_gt_f32_e64 s[18:19], v14, v10
	s_nop 1
	v_cndmask_b32_e64 v10, v10, v14, s[18:19]
	v_cmp_gt_f32_e64 s[20:21], v15, v10
	v_cndmask_b32_e64 v23, v23, 3, s[18:19]
	s_nop 0
	v_cndmask_b32_e64 v10, v10, v15, s[20:21]
	v_cmp_gt_f32_e64 s[18:19], v20, v10
	v_cmp_ngt_f32_e64 s[22:23], v20, v10
	v_cndmask_b32_e64 v23, v23, 4, s[20:21]
	v_cndmask_b32_e64 v10, v10, v20, s[18:19]
	v_mov_b32_e32 v24, v10
	v_cndmask_b32_e64 v23, v23, 5, s[18:19]
	s_and_b64 s[20:21], s[22:23], s[20:21]
	v_mov_b32_dpp v24, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v10, v24
	v_cmp_eq_u32_e64 s[26:27], 0, v23
	v_cmp_eq_u32_e64 s[34:35], 2, v23
	v_cndmask_b32_e64 v24, v10, v24, s[24:25]
	v_mov_b32_e32 v25, v24
	v_cmp_eq_u32_e64 s[36:37], 3, v23
	s_nop 0
	v_mov_b32_dpp v25, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[24:25]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[24:25]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[24:25]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[24:25]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[24:25]
	s_nop 0
	v_readlane_b32 s24, v24, 63
	s_nop 1
	v_cmp_eq_f32_e64 s[24:25], s24, v10
	s_ff1_i32_b64 s24, s[24:25]
	s_min_u32 s56, s24, 64
	s_mul_i32 s24, s56, 6
	v_readlane_b32 s25, v23, s56
	v_cmp_eq_u32_e64 s[22:23], s56, v0
	s_add_i32 s54, s24, s25
	v_cmp_eq_u32_e64 s[24:25], 1, v23
	s_and_b64 s[26:27], s[22:23], s[26:27]
	v_cndmask_b32_e64 v21, v21, v11, s[26:27]
	s_and_b64 s[26:27], s[22:23], s[24:25]
	v_cndmask_b32_e64 v13, v13, v11, s[26:27]
	s_and_b64 s[26:27], s[22:23], s[34:35]
	v_cndmask_b32_e64 v12, v12, v11, s[26:27]
	s_and_b64 s[26:27], s[22:23], s[36:37]
	v_cndmask_b32_e64 v14, v14, v11, s[26:27]
	s_and_b64 s[26:27], s[22:23], s[20:21]
	s_and_b64 s[22:23], s[22:23], s[18:19]
	v_cndmask_b32_e64 v15, v15, v11, s[26:27]
	v_cndmask_b32_e64 v11, v20, v11, s[22:23]
	v_cmp_gt_f32_e64 s[22:23], v13, v21
	v_cndmask_b32_e64 v24, v2, v3, s[24:25]
	v_cndmask_b32_e64 v24, v24, v4, s[34:35]
	v_cndmask_b32_e64 v13, v21, v13, s[22:23]
	v_cndmask_b32_e64 v20, 0, 1, s[22:23]
	v_cmp_gt_f32_e64 s[22:23], v12, v13
	v_cndmask_b32_e64 v24, v24, v5, s[36:37]
	v_cndmask_b32_e64 v24, v24, v38, s[20:21]
	v_cndmask_b32_e64 v12, v13, v12, s[22:23]
	v_cndmask_b32_e64 v13, v20, 2, s[22:23]
	v_cmp_gt_f32_e64 s[22:23], v14, v12
	s_nop 1
	v_cndmask_b32_e64 v12, v12, v14, s[22:23]
	v_cndmask_b32_e64 v13, v13, 3, s[22:23]
	v_cmp_gt_f32_e64 s[22:23], v15, v12
	s_nop 1
	v_cndmask_b32_e64 v12, v12, v15, s[22:23]
	v_cndmask_b32_e64 v13, v13, 4, s[22:23]
	v_cmp_ngt_f32_e64 s[26:27], v11, v12
	s_and_b64 s[22:23], s[22:23], s[26:27]
	s_nop 0
	v_cndmask_b32_e64 v11, v11, v12, s[26:27]
	v_cndmask_b32_e64 v12, 5, v13, s[26:27]
	v_cmp_eq_u32_e64 s[38:39], 1, v12
	v_cmp_eq_u32_e64 s[40:41], 2, v12
	v_cmp_eq_u32_e64 s[42:43], 3, v12
	v_cndmask_b32_e64 v2, v2, v3, s[38:39]
	v_cndmask_b32_e64 v2, v2, v4, s[40:41]
	v_cndmask_b32_e64 v2, v2, v5, s[42:43]
	v_mov_b32_e32 v5, v11
	v_cndmask_b32_e64 v4, v2, v38, s[22:23]
	v_cndmask_b32_e64 v2, v30, v32, s[24:25]
	v_mov_b32_dpp v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v11, v5
	v_cndmask_b32_e64 v2, v2, v26, s[34:35]
	v_cndmask_b32_e64 v2, v2, v28, s[36:37]
	v_cndmask_b32_e64 v5, v11, v5, s[24:25]
	v_mov_b32_e32 v13, v5
	v_cndmask_b32_e64 v2, v2, v34, s[20:21]
	v_cndmask_b32_e64 v2, v2, v36, s[18:19]
	v_mov_b32_dpp v13, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v5, v13
	v_readlane_b32 s20, v2, s56
	v_mov_b32_e32 v3, s54
	v_cndmask_b32_e64 v5, v5, v13, s[24:25]
	v_mov_b32_e32 v13, v5
	v_mov_b32_e32 v2, s20
	v_cmp_eq_u32_e64 s[20:21], 4, v0
	v_mov_b32_dpp v13, v13 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v5, v13
	v_cndmask_b32_e64 v2, v17, v2, s[20:21]
	v_cndmask_b32_e64 v3, v18, v3, s[20:21]
	v_cndmask_b32_e64 v5, v5, v13, s[24:25]
	v_mov_b32_e32 v13, v5
	s_nop 1
	v_mov_b32_dpp v13, v13 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v5, v13
	s_nop 1
	v_cndmask_b32_e64 v5, v5, v13, s[24:25]
	v_mov_b32_e32 v13, v5
	s_nop 1
	v_mov_b32_dpp v13, v13 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v5, v13
	s_nop 1
	v_cndmask_b32_e64 v5, v5, v13, s[24:25]
	v_mov_b32_e32 v13, v5
	s_nop 1
	v_mov_b32_dpp v13, v13 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[24:25], v5, v13
	s_nop 1
	v_cndmask_b32_e64 v5, v5, v13, s[24:25]
	s_nop 0
	v_readlane_b32 s24, v5, 63
	v_cndmask_b32_e64 v5, v30, v32, s[38:39]
	v_cndmask_b32_e64 v5, v5, v26, s[40:41]
	v_cmp_eq_f32_e64 s[24:25], s24, v11
	v_cndmask_b32_e64 v5, v5, v28, s[42:43]
	s_ff1_i32_b64 s24, s[24:25]
	v_cndmask_b32_e64 v5, v5, v34, s[22:23]
	s_min_u32 s57, s24, 64
	v_cndmask_b32_e64 v5, v36, v5, s[26:27]
	s_mul_i32 s24, s57, 6
	v_readlane_b32 s25, v12, s57
	v_readlane_b32 s22, v5, s57
	s_add_i32 s34, s24, s25
	v_cmp_eq_u32_e64 s[24:25], 5, v0
	v_mov_b32_e32 v5, s22
	v_cmp_gt_u32_e64 s[22:23], 6, v0
	v_cndmask_b32_e64 v2, v2, v5, s[24:25]
	v_mov_b32_e32 v5, s34
	v_cndmask_b32_e64 v3, v3, v5, s[24:25]
	v_cmp_gt_u32_e64 s[34:35], s17, v3
	v_cmp_lt_i32_e64 s[36:37], 0, v2
	s_and_b64 s[34:35], s[34:35], s[22:23]
	s_and_b64 s[34:35], s[34:35], s[36:37]
	v_cndmask_b32_e64 v2, 1, v2, s[34:35]
	v_cvt_f32_u32_e32 v5, v2
	v_sub_u32_e32 v12, 0, v2
	s_load_dwordx2 s[36:37], s[0:1], 0x58
	s_mul_i32 s0, s16, 0x9e3779b9
	v_rcp_f32_e32 v5, v5
	v_cndmask_b32_e64 v3, 0, v3, s[34:35]
	s_waitcnt lgkmcnt(0)
	v_mul_lo_u32 v3, v3, s36
	v_mul_f32_e32 v5, 0x4f7ffffe, v5
	v_cvt_u32_f32_e32 v5, v5
	s_mul_i32 s54, s36, 0xc00
	v_mul_lo_u32 v12, v12, v5
	v_mul_hi_u32 v12, v5, v12
	v_add_u32_e32 v5, v5, v12
	v_mul_hi_u32 v5, s0, v5
	v_mul_lo_u32 v5, v5, v2
	v_sub_u32_e32 v5, s0, v5
	v_sub_u32_e32 v12, v5, v2
	v_cmp_ge_u32_e64 s[0:1], v5, v2
	s_nop 1
	v_cndmask_b32_e64 v5, v5, v12, s[0:1]
	v_sub_u32_e32 v12, v5, v2
	v_cmp_ge_u32_e64 s[0:1], v5, v2
	s_nop 1
	v_cndmask_b32_e64 v2, v5, v12, s[0:1]
	v_add_lshl_u32 v2, v3, v2, 3
	buffer_load_dword v5, v2, s[52:55], 0 offen
	v_cndmask_b32_e64 v3, v16, v39, s[4:5]
	v_cndmask_b32_e32 v2, v1, v39, vcc
	v_pk_add_f32 v[2:3], v[6:7], v[2:3] neg_lo:[0,1] neg_hi:[0,1]
	s_nop 0
	v_readlane_b32 s33, v2, s33
	v_readlane_b32 s17, v3, s48
	v_cndmask_b32_e64 v3, v22, v39, s[14:15]
	v_cndmask_b32_e64 v2, v19, v39, s[10:11]
	v_pk_add_f32 v[2:3], v[8:9], v[2:3] neg_lo:[0,1] neg_hi:[0,1]
	s_nop 0
	v_readlane_b32 s15, v2, s49
	v_readlane_b32 s5, v3, s50
	v_cndmask_b32_e64 v3, v39, v4, s[26:27]
	v_cndmask_b32_e64 v2, v24, v39, s[18:19]
	v_pk_add_f32 v[2:3], v[10:11], v[2:3] neg_lo:[0,1] neg_hi:[0,1]
	s_nop 0
	v_readlane_b32 s14, v2, s56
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
.LBB0_3:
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
.LBB0_4:
	s_endpgm
.Lfunc_end0:
	.size	router_sqrtsoftplus_top6_e384_s5_eplb, .Lfunc_end0-router_sqrtsoftplus_top6_e384_s5_eplb
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel router_sqrtsoftplus_top6_e384_s5_eplb
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 96
		.amdhsa_user_sgpr_count 16
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 14
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 51
		.amdhsa_next_free_sgpr 60
		.amdhsa_accum_offset 52
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text

	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.num_vgpr, 51
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.num_agpr, 0
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.numbered_sgpr, 60
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.num_named_barrier, 0
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.private_seg_size, 0
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.uses_vcc, 1
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.uses_flat_scratch, 0
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.has_dyn_sized_stack, 0
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.has_recursion, 0
	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.has_indirect_call, 0
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.text
	.section	".note.GNU-stack","",@progbits
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .offset:         0
        .size:           8
        .value_kind:     by_value
      - .offset:         8
        .size:           8
        .value_kind:     by_value
      - .offset:         16
        .size:           8
        .value_kind:     by_value
      - .offset:         24
        .size:           8
        .value_kind:     by_value
      - .offset:         32
        .size:           8
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           8
        .value_kind:     by_value
      - .offset:         56
        .size:           8
        .value_kind:     by_value
      - .offset:         64
        .size:           8
        .value_kind:     by_value
      - .offset:         72
        .size:           8
        .value_kind:     by_value
      - .offset:         80
        .size:           8
        .value_kind:     by_value
      - .offset:         88
        .size:           4
        .value_kind:     by_value
      - .offset:         92
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 96
    .max_flat_workgroup_size: 64
    .name:           router_sqrtsoftplus_top6_e384_s5_eplb
    .private_segment_fixed_size: 0
    .reqd_workgroup_size:
      - 64
      - 1
      - 1
    .sgpr_count:     66
    .sgpr_spill_count: 0
    .symbol:         router_sqrtsoftplus_top6_e384_s5_eplb.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     51
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa-unknown-gfx950
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata

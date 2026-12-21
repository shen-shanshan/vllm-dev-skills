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
	s_cbranch_scc1 .LBB0_8
	s_mov_b64 s[56:57], s[2:3]
	s_mul_i32 s2, s16, 0x180
	v_mad_u32_u24 v1, v0, 6, s2
	s_mul_i32 s2, s12, 0x180
	s_mul_i32 s58, s12, 0x1e00
	s_and_b32 s57, s57, 0xffff
	s_mov_b32 s59, 0x27000
	v_lshlrev_b32_e32 v2, 2, v1
	v_add_u32_e32 v1, s2, v1
	buffer_load_dwordx4 v[6:9], v2, s[56:59], 0 offen
	buffer_load_dwordx2 v[26:27], v2, s[56:59], 0 offen offset:16
	v_lshlrev_b32_e32 v2, 2, v1
	v_add_u32_e32 v1, s2, v1
	buffer_load_dwordx4 v[10:13], v2, s[56:59], 0 offen
	buffer_load_dwordx2 v[28:29], v2, s[56:59], 0 offen offset:16
	v_lshlrev_b32_e32 v2, 2, v1
	v_add_u32_e32 v1, s2, v1
	buffer_load_dwordx4 v[14:17], v2, s[56:59], 0 offen
	buffer_load_dwordx2 v[30:31], v2, s[56:59], 0 offen offset:16
	v_lshlrev_b32_e32 v2, 2, v1
	buffer_load_dwordx4 v[18:21], v2, s[56:59], 0 offen
	buffer_load_dwordx2 v[32:33], v2, s[56:59], 0 offen offset:16
	v_add_lshl_u32 v1, v1, s2, 2
	buffer_load_dwordx4 v[22:25], v1, s[56:59], 0 offen
	buffer_load_dwordx2 v[34:35], v1, s[56:59], 0 offen offset:16
	s_and_b32 s5, s5, 0xffff
	s_movk_i32 s6, 0x600
	v_mul_u32_u24_e32 v1, 24, v0
	s_mov_b32 s7, s59
	buffer_load_dwordx4 v[2:5], v1, s[4:7], 0 offen
	s_mov_b64 s[40:41], s[10:11]
	s_mov_b32 s10, 0x3fb8aa3b
	s_mov_b32 s11, 0x41a00000
	s_mov_b32 s19, 0x800000
	s_mov_b64 s[44:45], s[14:15]
	s_mov_b32 s15, 0x3f317217
	s_mov_b32 s18, 0x7f800000
	v_mov_b32_e32 v36, 0x41b17218
	s_mov_b32 s14, 0xf800000
	v_mov_b32_e32 v37, 0x260
	s_load_dwordx4 s[48:51], s[0:1], 0x38
	s_load_dwordx2 s[52:53], s[0:1], 0x48
	s_movk_i32 s17, 0x180
	s_movk_i32 s58, 0xc00
	s_waitcnt lgkmcnt(0)
	s_and_b32 s57, s49, 0xffff
	s_mov_b32 s56, s48
	s_waitcnt vmcnt(8)
	v_pk_add_f32 v[8:9], v[8:9], v[12:13]
	s_waitcnt vmcnt(7)
	v_pk_add_f32 v[12:13], v[26:27], v[28:29]
	v_mov_b32_e32 v26, 0xf149f2ca
	s_waitcnt vmcnt(6)
	v_pk_add_f32 v[8:9], v[8:9], v[16:17]
	s_waitcnt vmcnt(5)
	v_pk_add_f32 v[12:13], v[12:13], v[30:31]
	s_waitcnt vmcnt(4)
	v_pk_add_f32 v[8:9], v[8:9], v[20:21]
	s_waitcnt vmcnt(3)
	v_pk_add_f32 v[12:13], v[12:13], v[32:33]
	s_waitcnt vmcnt(2)
	v_pk_add_f32 v[16:17], v[8:9], v[24:25]
	v_pk_mul_f32 v[8:9], v[16:17], s[10:11] op_sel_hi:[1,0]
	v_exp_f32_e32 v24, v8
	v_exp_f32_e32 v25, v9
	buffer_load_dwordx2 v[8:9], v1, s[4:7], 0 offen offset:16
	s_waitcnt vmcnt(2)
	v_pk_add_f32 v[12:13], v[12:13], v[34:35]
	v_pk_mul_f32 v[20:21], v[12:13], s[10:11] op_sel_hi:[1,0]
	v_pk_add_f32 v[24:25], v[24:25], 1.0 op_sel_hi:[1,0]
	v_cmp_gt_f32_e32 vcc, s19, v25
	v_cmp_gt_f32_e64 s[2:3], s19, v24
	v_exp_f32_e32 v20, v20
	v_cndmask_b32_e64 v1, 0, 32, vcc
	v_cndmask_b32_e64 v27, 0, 32, s[2:3]
	v_ldexp_f32 v1, v25, v1
	v_ldexp_f32 v24, v24, v27
	v_log_f32_e32 v1, v1
	v_log_f32_e32 v24, v24
	v_cndmask_b32_e32 v25, 0, v36, vcc
	v_cndmask_b32_e64 v27, 0, v36, s[2:3]
	v_mul_f32_e32 v28, 0x3f317217, v1
	v_mul_f32_e32 v29, 0x3f317217, v24
	v_fma_f32 v30, v1, s15, -v28
	v_fma_f32 v31, v24, s15, -v29
	v_fmac_f32_e32 v30, 0x3377d1cf, v1
	v_fmac_f32_e32 v31, 0x3377d1cf, v24
	v_add_f32_e32 v28, v28, v30
	v_cmp_lt_f32_e64 vcc, |v1|, s18
	v_add_f32_e32 v29, v29, v31
	v_exp_f32_e32 v21, v21
	v_cndmask_b32_e32 v1, v1, v28, vcc
	v_cmp_lt_f32_e64 vcc, |v24|, s18
	v_sub_f32_e32 v1, v1, v25
	v_pk_add_f32 v[20:21], v[20:21], 1.0 op_sel_hi:[1,0]
	v_cndmask_b32_e32 v24, v24, v29, vcc
	v_sub_f32_e32 v24, v24, v27
	v_cmp_lt_f32_e32 vcc, s11, v16
	v_cmp_gt_f32_e64 s[4:5], s19, v21
	v_pk_add_f32 v[6:7], v[6:7], v[10:11]
	v_cndmask_b32_e32 v16, v24, v16, vcc
	v_cmp_lt_f32_e32 vcc, s11, v17
	v_mul_f32_e32 v24, 0x4f800000, v16
	v_cmp_gt_f32_e64 s[2:3], s14, v16
	v_cndmask_b32_e32 v1, v1, v17, vcc
	v_mul_f32_e32 v17, 0x4f800000, v1
	v_cmp_gt_f32_e32 vcc, s14, v1
	v_cndmask_b32_e64 v16, v16, v24, s[2:3]
	v_sqrt_f32_e32 v24, v16
	v_cndmask_b32_e32 v1, v1, v17, vcc
	v_sqrt_f32_e32 v17, v1
	v_cndmask_b32_e64 v25, 0, 32, s[4:5]
	v_add_u32_e32 v29, -1, v24
	v_fma_f32 v33, -v29, v24, v16
	v_add_u32_e32 v27, -1, v17
	v_fma_f32 v31, -v27, v17, v1
	v_add_u32_e32 v28, 1, v17
	v_cmp_ge_f32_e64 s[6:7], 0, v31
	v_add_u32_e32 v30, 1, v24
	v_fma_f32 v32, -v28, v17, v1
	v_cndmask_b32_e64 v17, v17, v27, s[6:7]
	v_cmp_ge_f32_e64 s[6:7], 0, v33
	v_fma_f32 v34, -v30, v24, v16
	v_pk_add_f32 v[6:7], v[6:7], v[14:15]
	v_cndmask_b32_e64 v24, v24, v29, s[6:7]
	v_cmp_lt_f32_e64 s[6:7], 0, v32
	v_pk_add_f32 v[6:7], v[6:7], v[18:19]
	v_pk_add_f32 v[6:7], v[6:7], v[22:23]
	v_cndmask_b32_e64 v17, v17, v28, s[6:7]
	v_mul_f32_e32 v27, 0x37800000, v17
	v_cmp_lt_f32_e64 s[6:7], 0, v34
	v_cndmask_b32_e32 v17, v17, v27, vcc
	v_cmp_class_f32_e32 vcc, v1, v37
	v_cndmask_b32_e64 v24, v24, v30, s[6:7]
	v_mul_f32_e32 v28, 0x37800000, v24
	v_cndmask_b32_e32 v17, v17, v1, vcc
	v_ldexp_f32 v1, v21, v25
	v_log_f32_e32 v1, v1
	v_cndmask_b32_e64 v24, v24, v28, s[2:3]
	v_cmp_class_f32_e32 vcc, v16, v37
	v_pk_mul_f32 v[10:11], v[6:7], s[10:11] op_sel_hi:[1,0]
	v_mul_f32_e32 v21, 0x3f317217, v1
	v_cndmask_b32_e32 v16, v24, v16, vcc
	s_waitcnt vmcnt(1)
	v_pk_add_f32 v[16:17], v[4:5], v[16:17]
	v_cmp_o_f32_e32 vcc, v16, v16
	v_fma_f32 v24, v1, s15, -v21
	v_fmac_f32_e32 v24, 0x3377d1cf, v1
	v_cndmask_b32_e32 v16, v26, v16, vcc
	v_cmp_o_f32_e32 vcc, v17, v17
	v_add_f32_e32 v21, v21, v24
	v_cmp_lt_f32_e64 s[2:3], |v1|, s18
	v_cndmask_b32_e32 v17, v26, v17, vcc
	v_cmp_gt_f32_e32 vcc, s19, v20
	v_cndmask_b32_e64 v1, v1, v21, s[2:3]
	v_cndmask_b32_e64 v21, 0, v36, s[4:5]
	v_cndmask_b32_e64 v24, 0, 32, vcc
	v_ldexp_f32 v20, v20, v24
	v_log_f32_e32 v20, v20
	v_sub_f32_e32 v1, v1, v21
	v_exp_f32_e32 v10, v10
	v_exp_f32_e32 v11, v11
	v_mul_f32_e32 v21, 0x3f317217, v20
	v_fma_f32 v24, v20, s15, -v21
	v_fmac_f32_e32 v24, 0x3377d1cf, v20
	v_add_f32_e32 v21, v21, v24
	v_cmp_lt_f32_e64 s[2:3], |v20|, s18
	v_pk_add_f32 v[10:11], v[10:11], 1.0 op_sel_hi:[1,0]
	s_nop 0
	v_cndmask_b32_e64 v20, v20, v21, s[2:3]
	v_cndmask_b32_e32 v21, 0, v36, vcc
	v_cmp_lt_f32_e32 vcc, s11, v13
	v_sub_f32_e32 v20, v20, v21
	v_cmp_lt_f32_e64 s[2:3], s11, v12
	v_cndmask_b32_e32 v1, v1, v13, vcc
	v_mul_f32_e32 v13, 0x4f800000, v1
	v_cmp_gt_f32_e32 vcc, s14, v1
	v_cndmask_b32_e64 v12, v20, v12, s[2:3]
	s_nop 0
	v_cndmask_b32_e32 v1, v1, v13, vcc
	v_sqrt_f32_e32 v13, v1
	s_nop 0
	v_add_u32_e32 v20, -1, v13
	v_fma_f32 v21, -v20, v13, v1
	v_cmp_ge_f32_e64 s[2:3], 0, v21
	v_add_u32_e32 v21, 1, v13
	s_nop 0
	v_cndmask_b32_e64 v20, v13, v20, s[2:3]
	v_fma_f32 v13, -v21, v13, v1
	v_cmp_lt_f32_e64 s[2:3], 0, v13
	s_nop 1
	v_cndmask_b32_e64 v13, v20, v21, s[2:3]
	v_mul_f32_e32 v21, 0x4f800000, v12
	v_cmp_gt_f32_e64 s[2:3], s14, v12
	v_mul_f32_e32 v20, 0x37800000, v13
	v_cndmask_b32_e32 v13, v13, v20, vcc
	v_cndmask_b32_e64 v12, v12, v21, s[2:3]
	v_sqrt_f32_e32 v21, v12
	v_cmp_class_f32_e32 vcc, v1, v37
	s_nop 1
	v_cndmask_b32_e32 v13, v13, v1, vcc
	v_add_u32_e32 v1, -1, v21
	v_fma_f32 v20, -v1, v21, v12
	v_cmp_ge_f32_e32 vcc, 0, v20
	v_add_u32_e32 v20, 1, v21
	s_nop 0
	v_cndmask_b32_e32 v1, v21, v1, vcc
	v_fma_f32 v21, -v20, v21, v12
	v_cmp_lt_f32_e32 vcc, 0, v21
	s_nop 1
	v_cndmask_b32_e32 v1, v1, v20, vcc
	v_mul_f32_e32 v20, 0x37800000, v1
	v_cndmask_b32_e64 v1, v1, v20, s[2:3]
	v_cmp_class_f32_e32 vcc, v12, v37
	s_nop 1
	v_cndmask_b32_e32 v12, v1, v12, vcc
	v_cmp_gt_f32_e32 vcc, s19, v11
	s_waitcnt vmcnt(0)
	v_pk_add_f32 v[12:13], v[8:9], v[12:13]
	v_cmp_o_f32_e64 s[2:3], v12, v12
	v_cndmask_b32_e64 v1, 0, 32, vcc
	v_ldexp_f32 v1, v11, v1
	v_log_f32_e32 v1, v1
	v_cndmask_b32_e64 v11, v26, v12, s[2:3]
	v_cmp_o_f32_e64 s[2:3], v13, v13
	v_cmp_lt_f32_e64 s[4:5], |v1|, s18
	s_nop 0
	v_cndmask_b32_e64 v12, v26, v13, s[2:3]
	v_mul_f32_e32 v13, 0x3f317217, v1
	v_fma_f32 v14, v1, s15, -v13
	v_fmac_f32_e32 v14, 0x3377d1cf, v1
	v_cmp_gt_f32_e64 s[2:3], s19, v10
	v_add_f32_e32 v13, v13, v14
	v_cndmask_b32_e64 v1, v1, v13, s[4:5]
	v_cndmask_b32_e64 v14, 0, 32, s[2:3]
	v_ldexp_f32 v10, v10, v14
	v_log_f32_e32 v10, v10
	v_cndmask_b32_e32 v13, 0, v36, vcc
	v_sub_f32_e32 v1, v1, v13
	v_mul_f32_e32 v13, 0x3f317217, v10
	v_fma_f32 v14, v10, s15, -v13
	v_fmac_f32_e32 v14, 0x3377d1cf, v10
	v_add_f32_e32 v13, v13, v14
	v_cmp_lt_f32_e64 vcc, |v10|, s18
	s_nop 1
	v_cndmask_b32_e32 v10, v10, v13, vcc
	v_cmp_lt_f32_e32 vcc, s11, v7
	v_cndmask_b32_e64 v13, 0, v36, s[2:3]
	v_sub_f32_e32 v10, v10, v13
	v_cndmask_b32_e32 v1, v1, v7, vcc
	v_mul_f32_e32 v7, 0x4f800000, v1
	v_cmp_gt_f32_e32 vcc, s14, v1
	v_cmp_lt_f32_e64 s[2:3], s11, v6
	s_nop 0
	v_cndmask_b32_e32 v1, v1, v7, vcc
	v_sqrt_f32_e32 v7, v1
	v_cndmask_b32_e64 v6, v10, v6, s[2:3]
	v_add_u32_e32 v10, -1, v7
	v_fma_f32 v13, -v10, v7, v1
	v_cmp_ge_f32_e64 s[2:3], 0, v13
	v_add_u32_e32 v13, 1, v7
	s_nop 0
	v_cndmask_b32_e64 v10, v7, v10, s[2:3]
	v_fma_f32 v7, -v13, v7, v1
	v_cmp_lt_f32_e64 s[2:3], 0, v7
	s_nop 1
	v_cndmask_b32_e64 v7, v10, v13, s[2:3]
	v_mul_f32_e32 v13, 0x4f800000, v6
	v_cmp_gt_f32_e64 s[2:3], s14, v6
	v_mul_f32_e32 v10, 0x37800000, v7
	v_cndmask_b32_e32 v7, v7, v10, vcc
	v_cndmask_b32_e64 v6, v6, v13, s[2:3]
	v_sqrt_f32_e32 v13, v6
	v_cmp_class_f32_e32 vcc, v1, v37
	s_nop 1
	v_cndmask_b32_e32 v7, v7, v1, vcc
	v_add_u32_e32 v1, -1, v13
	v_fma_f32 v10, -v1, v13, v6
	v_cmp_ge_f32_e32 vcc, 0, v10
	v_add_u32_e32 v10, 1, v13
	s_nop 0
	v_cndmask_b32_e32 v1, v13, v1, vcc
	v_fma_f32 v13, -v10, v13, v6
	v_cmp_lt_f32_e32 vcc, 0, v13
	s_nop 1
	v_cndmask_b32_e32 v1, v1, v10, vcc
	v_mul_f32_e32 v10, 0x37800000, v1
	v_cndmask_b32_e64 v1, v1, v10, s[2:3]
	v_cmp_class_f32_e32 vcc, v6, v37
	s_nop 1
	v_cndmask_b32_e32 v6, v1, v6, vcc
	v_pk_add_f32 v[6:7], v[2:3], v[6:7]
	v_cmp_o_f32_e32 vcc, v6, v6
	s_nop 1
	v_cndmask_b32_e32 v1, v26, v6, vcc
	v_cmp_o_f32_e32 vcc, v7, v7
	s_nop 1
	v_cndmask_b32_e32 v7, v26, v7, vcc
	v_cmp_gt_f32_e32 vcc, v7, v1
	s_nop 1
	v_cndmask_b32_e32 v6, v1, v7, vcc
	v_cndmask_b32_e64 v10, 0, 1, vcc
	v_cmp_gt_f32_e32 vcc, v16, v6
	s_nop 1
	v_cndmask_b32_e32 v6, v6, v16, vcc
	v_cndmask_b32_e64 v10, v10, 2, vcc
	v_cmp_gt_f32_e32 vcc, v17, v6
	s_nop 1
	v_cndmask_b32_e32 v6, v6, v17, vcc
	v_cndmask_b32_e64 v10, v10, 3, vcc
	v_cmp_gt_f32_e32 vcc, v11, v6
	s_nop 1
	v_cndmask_b32_e32 v6, v6, v11, vcc
	v_cmp_gt_f32_e64 s[6:7], v12, v6
	v_cmp_ngt_f32_e64 s[2:3], v12, v6
	v_cndmask_b32_e64 v10, v10, 4, vcc
	v_cndmask_b32_e64 v6, v6, v12, s[6:7]
	v_mov_b32_e32 v13, v6
	v_cndmask_b32_e64 v10, v10, 5, s[6:7]
	v_cmp_eq_u32_e64 s[10:11], 0, v10
	v_mov_b32_dpp v13, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[4:5], v6, v13
	s_and_b64 vcc, s[2:3], vcc
	s_nop 0
	v_cndmask_b32_e64 v13, v6, v13, s[4:5]
	v_mov_b32_e32 v14, v13
	s_nop 1
	v_mov_b32_dpp v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[4:5], v13, v14
	s_nop 1
	v_cndmask_b32_e64 v13, v13, v14, s[4:5]
	v_mov_b32_e32 v14, v13
	s_nop 1
	v_mov_b32_dpp v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[4:5], v13, v14
	s_nop 1
	v_cndmask_b32_e64 v13, v13, v14, s[4:5]
	v_mov_b32_e32 v14, v13
	s_nop 1
	v_mov_b32_dpp v14, v14 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[4:5], v13, v14
	s_nop 1
	v_cndmask_b32_e64 v13, v13, v14, s[4:5]
	v_mov_b32_e32 v14, v13
	s_nop 1
	v_mov_b32_dpp v14, v14 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[4:5], v13, v14
	s_nop 1
	v_cndmask_b32_e64 v13, v13, v14, s[4:5]
	v_mov_b32_e32 v14, v13
	s_nop 1
	v_mov_b32_dpp v14, v14 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[4:5], v13, v14
	s_nop 1
	v_cndmask_b32_e64 v13, v13, v14, s[4:5]
	s_nop 0
	v_readlane_b32 s4, v13, 63
	v_mov_b32_e32 v13, 0xff800000
	s_nop 0
	v_cmp_eq_f32_e64 s[4:5], s4, v6
	s_ff1_i32_b64 s4, s[4:5]
	s_min_u32 s33, s4, 64
	s_mul_i32 s4, s33, 6
	v_readlane_b32 s5, v10, s33
	s_add_i32 s20, s4, s5
	v_cmp_eq_u32_e64 s[4:5], s33, v0
	s_and_b64 s[10:11], s[4:5], s[10:11]
	v_cndmask_b32_e64 v1, v1, v13, s[10:11]
	v_cmp_eq_u32_e64 s[10:11], 1, v10
	v_mov_b32_e32 v19, s20
	s_nop 0
	v_cndmask_b32_e64 v14, v2, v3, s[10:11]
	s_and_b64 s[10:11], s[4:5], s[10:11]
	v_cndmask_b32_e64 v15, v7, v13, s[10:11]
	v_cmp_eq_u32_e64 s[10:11], 2, v10
	s_nop 1
	v_cndmask_b32_e64 v7, v14, v4, s[10:11]
	s_and_b64 s[10:11], s[4:5], s[10:11]
	v_cndmask_b32_e64 v14, v16, v13, s[10:11]
	v_cmp_eq_u32_e64 s[10:11], 3, v10
	s_nop 1
	v_cndmask_b32_e64 v7, v7, v5, s[10:11]
	v_cndmask_b32_e32 v16, v7, v8, vcc
	s_and_b64 vcc, s[4:5], vcc
	v_cndmask_b32_e32 v11, v11, v13, vcc
	s_and_b64 vcc, s[4:5], s[6:7]
	v_cndmask_b32_e32 v12, v12, v13, vcc
	v_cmp_gt_f32_e32 vcc, v15, v1
	s_and_b64 s[10:11], s[4:5], s[10:11]
	v_cndmask_b32_e64 v10, v17, v13, s[10:11]
	v_cndmask_b32_e32 v7, v1, v15, vcc
	v_cndmask_b32_e64 v17, 0, 1, vcc
	v_cmp_gt_f32_e32 vcc, v14, v7
	s_nop 1
	v_cndmask_b32_e32 v7, v7, v14, vcc
	v_cndmask_b32_e64 v17, v17, 2, vcc
	v_cmp_gt_f32_e32 vcc, v10, v7
	s_nop 1
	v_cndmask_b32_e32 v7, v7, v10, vcc
	v_cndmask_b32_e64 v17, v17, 3, vcc
	v_cmp_gt_f32_e32 vcc, v11, v7
	s_nop 1
	v_cndmask_b32_e32 v7, v7, v11, vcc
	v_cmp_gt_f32_e64 s[10:11], v12, v7
	v_cmp_ngt_f32_e64 s[2:3], v12, v7
	v_cndmask_b32_e64 v17, v17, 4, vcc
	v_cndmask_b32_e64 v7, v7, v12, s[10:11]
	v_mov_b32_e32 v20, v7
	v_cndmask_b32_e64 v17, v17, 5, s[10:11]
	v_cmp_eq_u32_e64 s[4:5], 1, v17
	v_mov_b32_dpp v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v7, v20
	v_cndmask_b32_e64 v18, v2, v3, s[4:5]
	v_cmp_eq_u32_e64 s[14:15], 2, v17
	v_cndmask_b32_e64 v20, v7, v20, s[20:21]
	v_mov_b32_e32 v21, v20
	v_cndmask_b32_e64 v18, v18, v4, s[14:15]
	v_cmp_eq_u32_e64 s[18:19], 3, v17
	v_mov_b32_dpp v21, v21 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v20, v21
	v_cndmask_b32_e64 v18, v18, v5, s[18:19]
	s_and_b64 s[2:3], s[2:3], vcc
	v_cndmask_b32_e64 v20, v20, v21, s[20:21]
	v_mov_b32_e32 v21, v20
	v_cmp_eq_u32_e64 s[22:23], 0, v17
	v_cndmask_b32_e64 v18, v18, v8, s[2:3]
	v_mov_b32_dpp v21, v21 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[20:21], v20, v21
	v_cmp_eq_u32_e32 vcc, 0, v0
	s_nop 0
	v_cndmask_b32_e64 v20, v20, v21, s[20:21]
	v_mov_b32_e32 v21, v20
	v_cndmask_b32_e32 v19, 0, v19, vcc
	s_nop 0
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
	v_cmp_eq_f32_e64 s[20:21], s20, v7
	s_ff1_i32_b64 s20, s[20:21]
	s_min_u32 s38, s20, 64
	s_mul_i32 s20, s38, 6
	v_readlane_b32 s21, v17, s38
	s_add_i32 s24, s20, s21
	v_cmp_eq_u32_e64 s[20:21], s38, v0
	s_and_b64 s[4:5], s[20:21], s[4:5]
	s_and_b64 s[22:23], s[20:21], s[22:23]
	v_cndmask_b32_e64 v15, v15, v13, s[4:5]
	s_and_b64 s[4:5], s[20:21], s[14:15]
	s_and_b64 s[2:3], s[20:21], s[2:3]
	v_cndmask_b32_e64 v1, v1, v13, s[22:23]
	v_cndmask_b32_e64 v14, v14, v13, s[4:5]
	s_and_b64 s[4:5], s[20:21], s[18:19]
	v_cndmask_b32_e64 v11, v11, v13, s[2:3]
	s_and_b64 s[2:3], s[20:21], s[10:11]
	v_cndmask_b32_e64 v17, v10, v13, s[4:5]
	v_cndmask_b32_e64 v12, v12, v13, s[2:3]
	v_mov_b32_e32 v10, s24
	v_cmp_eq_u32_e64 s[2:3], 1, v0
	v_cmp_gt_f32_e64 s[4:5], v15, v1
	s_nop 0
	v_cndmask_b32_e64 v19, v19, v10, s[2:3]
	v_cndmask_b32_e64 v10, v1, v15, s[4:5]
	v_cndmask_b32_e64 v20, 0, 1, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v14, v10
	s_nop 1
	v_cndmask_b32_e64 v10, v10, v14, s[4:5]
	v_cndmask_b32_e64 v20, v20, 2, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v17, v10
	s_nop 1
	v_cndmask_b32_e64 v10, v10, v17, s[4:5]
	v_cndmask_b32_e64 v20, v20, 3, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v11, v10
	s_nop 1
	v_cndmask_b32_e64 v10, v10, v11, s[4:5]
	v_cmp_gt_f32_e64 s[20:21], v12, v10
	v_cmp_ngt_f32_e64 s[14:15], v12, v10
	v_cndmask_b32_e64 v20, v20, 4, s[4:5]
	v_cndmask_b32_e64 v10, v10, v12, s[20:21]
	v_mov_b32_e32 v21, v10
	v_cndmask_b32_e64 v20, v20, 5, s[20:21]
	v_cmp_eq_u32_e64 s[22:23], 0, v20
	v_mov_b32_dpp v21, v21 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v10, v21
	s_and_b64 s[4:5], s[14:15], s[4:5]
	s_nop 0
	v_cndmask_b32_e64 v21, v10, v21, s[18:19]
	v_mov_b32_e32 v22, v21
	s_nop 1
	v_mov_b32_dpp v22, v22 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v21, v22
	s_nop 1
	v_cndmask_b32_e64 v21, v21, v22, s[18:19]
	v_mov_b32_e32 v22, v21
	s_nop 1
	v_mov_b32_dpp v22, v22 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v21, v22
	s_nop 1
	v_cndmask_b32_e64 v21, v21, v22, s[18:19]
	v_mov_b32_e32 v22, v21
	s_nop 1
	v_mov_b32_dpp v22, v22 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v21, v22
	s_nop 1
	v_cndmask_b32_e64 v21, v21, v22, s[18:19]
	v_mov_b32_e32 v22, v21
	s_nop 1
	v_mov_b32_dpp v22, v22 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v21, v22
	s_nop 1
	v_cndmask_b32_e64 v21, v21, v22, s[18:19]
	v_mov_b32_e32 v22, v21
	s_nop 1
	v_mov_b32_dpp v22, v22 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v21, v22
	s_nop 1
	v_cndmask_b32_e64 v21, v21, v22, s[18:19]
	s_nop 0
	v_readlane_b32 s18, v21, 63
	s_nop 1
	v_cmp_eq_f32_e64 s[18:19], s18, v10
	s_ff1_i32_b64 s18, s[18:19]
	s_min_u32 s42, s18, 64
	s_mul_i32 s18, s42, 6
	v_readlane_b32 s19, v20, s42
	s_add_i32 s28, s18, s19
	v_cmp_eq_u32_e64 s[18:19], s42, v0
	s_and_b64 s[22:23], s[18:19], s[22:23]
	v_cndmask_b32_e64 v1, v1, v13, s[22:23]
	v_cmp_eq_u32_e64 s[22:23], 1, v20
	v_mov_b32_e32 v24, s28
	s_nop 0
	v_cndmask_b32_e64 v21, v2, v3, s[22:23]
	s_and_b64 s[22:23], s[18:19], s[22:23]
	v_cndmask_b32_e64 v15, v15, v13, s[22:23]
	v_cmp_eq_u32_e64 s[22:23], 2, v20
	s_nop 1
	v_cndmask_b32_e64 v21, v21, v4, s[22:23]
	s_and_b64 s[22:23], s[18:19], s[22:23]
	v_cndmask_b32_e64 v14, v14, v13, s[22:23]
	v_cmp_eq_u32_e64 s[22:23], 3, v20
	s_nop 1
	v_cndmask_b32_e64 v20, v21, v5, s[22:23]
	v_cndmask_b32_e64 v20, v20, v8, s[4:5]
	s_and_b64 s[4:5], s[18:19], s[4:5]
	v_cndmask_b32_e64 v21, v11, v13, s[4:5]
	s_and_b64 s[4:5], s[18:19], s[20:21]
	v_cndmask_b32_e64 v12, v12, v13, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v15, v1
	s_and_b64 s[22:23], s[18:19], s[22:23]
	v_cndmask_b32_e64 v17, v17, v13, s[22:23]
	v_cndmask_b32_e64 v11, v1, v15, s[4:5]
	v_cndmask_b32_e64 v22, 0, 1, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v14, v11
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v14, s[4:5]
	v_cndmask_b32_e64 v22, v22, 2, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v17, v11
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v17, s[4:5]
	v_cndmask_b32_e64 v22, v22, 3, s[4:5]
	v_cmp_gt_f32_e64 s[4:5], v21, v11
	s_nop 1
	v_cndmask_b32_e64 v11, v11, v21, s[4:5]
	v_cmp_ngt_f32_e64 s[14:15], v12, v11
	v_cmp_gt_f32_e64 s[22:23], v12, v11
	v_cndmask_b32_e64 v22, v22, 4, s[4:5]
	s_and_b64 s[14:15], s[14:15], s[4:5]
	v_cndmask_b32_e64 v11, v11, v12, s[22:23]
	v_cmp_eq_u32_e64 s[4:5], 2, v0
	v_cndmask_b32_e64 v22, v22, 5, s[22:23]
	v_cmp_eq_u32_e64 s[18:19], 1, v22
	v_cndmask_b32_e64 v19, v19, v24, s[4:5]
	v_mov_b32_e32 v24, v11
	v_cndmask_b32_e64 v23, v2, v3, s[18:19]
	v_cmp_eq_u32_e64 s[24:25], 2, v22
	v_mov_b32_dpp v24, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[28:29], v11, v24
	v_cndmask_b32_e64 v23, v23, v4, s[24:25]
	v_cmp_eq_u32_e64 s[26:27], 3, v22
	v_cndmask_b32_e64 v24, v11, v24, s[28:29]
	v_mov_b32_e32 v25, v24
	v_cndmask_b32_e64 v23, v23, v5, s[26:27]
	v_cmp_eq_u32_e64 s[30:31], 0, v22
	v_mov_b32_dpp v25, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[28:29], v24, v25
	v_cndmask_b32_e64 v23, v23, v8, s[14:15]
	s_nop 0
	v_cndmask_b32_e64 v24, v24, v25, s[28:29]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[28:29], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[28:29]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[28:29], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[28:29]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[28:29], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[28:29]
	v_mov_b32_e32 v25, v24
	s_nop 1
	v_mov_b32_dpp v25, v25 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[28:29], v24, v25
	s_nop 1
	v_cndmask_b32_e64 v24, v24, v25, s[28:29]
	s_nop 0
	v_readlane_b32 s28, v24, 63
	s_nop 1
	v_cmp_eq_f32_e64 s[28:29], s28, v11
	s_ff1_i32_b64 s28, s[28:29]
	s_min_u32 s43, s28, 64
	s_mul_i32 s28, s43, 6
	v_readlane_b32 s29, v22, s43
	s_add_i32 s34, s28, s29
	v_cmp_eq_u32_e64 s[28:29], s43, v0
	s_and_b64 s[30:31], s[28:29], s[30:31]
	s_and_b64 s[18:19], s[28:29], s[18:19]
	s_and_b64 s[14:15], s[28:29], s[14:15]
	v_cndmask_b32_e64 v1, v1, v13, s[30:31]
	v_cndmask_b32_e64 v15, v15, v13, s[18:19]
	s_and_b64 s[18:19], s[28:29], s[24:25]
	v_cndmask_b32_e64 v21, v21, v13, s[14:15]
	s_and_b64 s[14:15], s[28:29], s[22:23]
	v_cndmask_b32_e64 v14, v14, v13, s[18:19]
	s_and_b64 s[18:19], s[28:29], s[26:27]
	v_cndmask_b32_e64 v22, v12, v13, s[14:15]
	v_mov_b32_e32 v12, s34
	v_cmp_eq_u32_e64 s[28:29], 3, v0
	v_cmp_gt_f32_e64 s[14:15], v15, v1
	v_cndmask_b32_e64 v17, v17, v13, s[18:19]
	v_cndmask_b32_e64 v19, v19, v12, s[28:29]
	v_cndmask_b32_e64 v12, v1, v15, s[14:15]
	v_cndmask_b32_e64 v24, 0, 1, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v14, v12
	s_nop 1
	v_cndmask_b32_e64 v12, v12, v14, s[14:15]
	v_cndmask_b32_e64 v24, v24, 2, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v17, v12
	s_nop 1
	v_cndmask_b32_e64 v12, v12, v17, s[14:15]
	v_cndmask_b32_e64 v24, v24, 3, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v21, v12
	s_nop 1
	v_cndmask_b32_e64 v12, v12, v21, s[14:15]
	v_cmp_gt_f32_e64 s[24:25], v22, v12
	v_cmp_ngt_f32_e64 s[18:19], v22, v12
	v_cndmask_b32_e64 v24, v24, 4, s[14:15]
	v_cndmask_b32_e64 v12, v12, v22, s[24:25]
	v_mov_b32_e32 v25, v12
	v_cndmask_b32_e64 v24, v24, 5, s[24:25]
	v_cmp_eq_u32_e64 s[30:31], 2, v24
	v_mov_b32_dpp v25, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[26:27], v12, v25
	v_cmp_eq_u32_e64 s[34:35], 3, v24
	s_and_b64 s[14:15], s[18:19], s[14:15]
	v_cndmask_b32_e64 v25, v12, v25, s[26:27]
	v_mov_b32_e32 v26, v25
	v_cmp_eq_u32_e64 s[36:37], 0, v24
	s_nop 0
	v_mov_b32_dpp v26, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[26:27], v25, v26
	s_nop 1
	v_cndmask_b32_e64 v25, v25, v26, s[26:27]
	v_mov_b32_e32 v26, v25
	s_nop 1
	v_mov_b32_dpp v26, v26 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[26:27], v25, v26
	s_nop 1
	v_cndmask_b32_e64 v25, v25, v26, s[26:27]
	v_mov_b32_e32 v26, v25
	s_nop 1
	v_mov_b32_dpp v26, v26 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[26:27], v25, v26
	s_nop 1
	v_cndmask_b32_e64 v25, v25, v26, s[26:27]
	v_mov_b32_e32 v26, v25
	s_nop 1
	v_mov_b32_dpp v26, v26 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[26:27], v25, v26
	s_nop 1
	v_cndmask_b32_e64 v25, v25, v26, s[26:27]
	v_mov_b32_e32 v26, v25
	s_nop 1
	v_mov_b32_dpp v26, v26 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[26:27], v25, v26
	s_nop 1
	v_cndmask_b32_e64 v25, v25, v26, s[26:27]
	s_nop 0
	v_readlane_b32 s26, v25, 63
	s_nop 1
	v_cmp_eq_f32_e64 s[26:27], s26, v12
	s_ff1_i32_b64 s26, s[26:27]
	s_min_u32 s46, s26, 64
	s_mul_i32 s26, s46, 6
	v_readlane_b32 s27, v24, s46
	s_add_i32 s39, s26, s27
	v_cmp_eq_u32_e64 s[26:27], 1, v24
	v_cmp_eq_u32_e64 s[18:19], s46, v0
	s_and_b64 s[36:37], s[18:19], s[36:37]
	v_cndmask_b32_e64 v25, v2, v3, s[26:27]
	v_cndmask_b32_e64 v25, v25, v4, s[30:31]
	v_cndmask_b32_e64 v25, v25, v5, s[34:35]
	s_and_b64 s[26:27], s[18:19], s[26:27]
	v_cndmask_b32_e64 v25, v25, v8, s[14:15]
	v_cndmask_b32_e64 v15, v15, v13, s[26:27]
	s_and_b64 s[26:27], s[18:19], s[30:31]
	s_and_b64 s[14:15], s[18:19], s[14:15]
	v_cndmask_b32_e64 v1, v1, v13, s[36:37]
	v_cndmask_b32_e64 v14, v14, v13, s[26:27]
	s_and_b64 s[26:27], s[18:19], s[34:35]
	v_cndmask_b32_e64 v21, v21, v13, s[14:15]
	s_and_b64 s[14:15], s[18:19], s[24:25]
	v_cndmask_b32_e64 v17, v17, v13, s[26:27]
	v_cndmask_b32_e64 v13, v22, v13, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v15, v1
	v_cmp_gt_u32_e64 s[26:27], 6, v0
	s_nop 0
	v_cndmask_b32_e64 v1, v1, v15, s[14:15]
	v_cndmask_b32_e64 v15, 0, 1, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v14, v1
	s_nop 1
	v_cndmask_b32_e64 v1, v1, v14, s[14:15]
	v_cndmask_b32_e64 v14, v15, 2, s[14:15]
	v_cmp_gt_f32_e64 s[14:15], v17, v1
	s_nop 1
	v_cndmask_b32_e64 v1, v1, v17, s[14:15]
	v_cmp_gt_f32_e64 s[30:31], v21, v1
	v_cndmask_b32_e64 v14, v14, 3, s[14:15]
	v_cmp_eq_u32_e64 s[14:15], 4, v0
	v_cndmask_b32_e64 v1, v1, v21, s[30:31]
	v_cmp_ngt_f32_e64 s[34:35], v13, v1
	v_cndmask_b32_e64 v14, v14, 4, s[30:31]
	s_nop 0
	v_cndmask_b32_e64 v13, v13, v1, s[34:35]
	v_cndmask_b32_e64 v17, 5, v14, s[34:35]
	v_mov_b32_e32 v14, v13
	v_mov_b32_e32 v1, s39
	v_cndmask_b32_e64 v1, v19, v1, s[14:15]
	v_mov_b32_dpp v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v13, v14
	s_nop 1
	v_cndmask_b32_e64 v14, v13, v14, s[18:19]
	v_mov_b32_e32 v15, v14
	s_nop 1
	v_mov_b32_dpp v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v14, v15
	s_nop 1
	v_cndmask_b32_e64 v14, v14, v15, s[18:19]
	v_mov_b32_e32 v15, v14
	s_nop 1
	v_mov_b32_dpp v15, v15 row_half_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v14, v15
	s_nop 1
	v_cndmask_b32_e64 v14, v14, v15, s[18:19]
	v_mov_b32_e32 v15, v14
	s_nop 1
	v_mov_b32_dpp v15, v15 row_mirror row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v14, v15
	s_nop 1
	v_cndmask_b32_e64 v14, v14, v15, s[18:19]
	v_mov_b32_e32 v15, v14
	s_nop 1
	v_mov_b32_dpp v15, v15 row_bcast:15 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v14, v15
	s_nop 1
	v_cndmask_b32_e64 v14, v14, v15, s[18:19]
	v_mov_b32_e32 v15, v14
	s_nop 1
	v_mov_b32_dpp v15, v15 row_bcast:31 row_mask:0xf bank_mask:0xf
	v_cmp_lt_f32_e64 s[18:19], v14, v15
	s_nop 1
	v_cndmask_b32_e64 v14, v14, v15, s[18:19]
	v_cndmask_b32_e64 v15, v18, v9, s[10:11]
	v_readlane_b32 s18, v14, 63
	s_nop 1
	v_cmp_eq_f32_e64 s[18:19], s18, v13
	s_ff1_i32_b64 s18, s[18:19]
	s_min_u32 s47, s18, 64
	s_mul_i32 s18, s47, 6
	v_readlane_b32 s19, v17, s47
	s_add_i32 s18, s18, s19
	v_mov_b32_e32 v14, s18
	v_cmp_eq_u32_e64 s[18:19], 5, v0
	s_nop 1
	v_cndmask_b32_e64 v1, v1, v14, s[18:19]
	v_cmp_gt_u32_e64 s[36:37], s17, v1
	s_and_b64 s[36:37], s[26:27], s[36:37]
	s_nop 0
	v_cndmask_b32_e64 v1, 0, v1, s[36:37]
	v_lshlrev_b32_e32 v14, 3, v1
	buffer_load_dword v19, v14, s[56:59], 0 offen
	v_cndmask_b32_e64 v14, v16, v9, s[6:7]
	v_cmp_eq_u32_e64 s[6:7], 1, v17
	v_pk_add_f32 v[6:7], v[6:7], v[14:15] neg_lo:[0,1] neg_hi:[0,1]
	s_nop 0
	v_cndmask_b32_e64 v2, v2, v3, s[6:7]
	v_cmp_eq_u32_e64 s[6:7], 2, v17
	v_readlane_b32 s39, v6, s33
	v_readlane_b32 s33, v7, s38
	v_cndmask_b32_e64 v2, v2, v4, s[6:7]
	v_cmp_eq_u32_e64 s[6:7], 3, v17
	v_cndmask_b32_e64 v7, v23, v9, s[22:23]
	v_cndmask_b32_e64 v6, v20, v9, s[20:21]
	v_cndmask_b32_e64 v2, v2, v5, s[6:7]
	s_and_b64 s[6:7], s[30:31], s[34:35]
	v_cndmask_b32_e64 v2, v2, v8, s[6:7]
	v_cndmask_b32_e64 v3, v9, v2, s[34:35]
	v_cndmask_b32_e64 v2, v25, v9, s[24:25]
	v_pk_add_f32 v[2:3], v[12:13], v[2:3] neg_lo:[0,1] neg_hi:[0,1]
	v_pk_add_f32 v[6:7], v[10:11], v[6:7] neg_lo:[0,1] neg_hi:[0,1]
	v_readlane_b32 s25, v2, s46
	v_readlane_b32 s38, v6, s42
	v_readlane_b32 s17, v7, s43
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
.LBB0_3:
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
.LBB0_5:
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
.LBB0_7:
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
.LBB0_8:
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
		.amdhsa_next_free_vgpr 38
		.amdhsa_next_free_sgpr 60
		.amdhsa_accum_offset 40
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

	.set .Lrouter_sqrtsoftplus_top6_e384_s5_eplb.num_vgpr, 38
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
    .vgpr_count:     38
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa-unknown-gfx950
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata

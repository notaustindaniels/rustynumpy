//! Tables for the vectorised functions.
//!
//! Taken from `umath/loops_hyperbolic.dispatch.cpp.src` and `umath/npy_simd_data.h`.
//! They are given as bit patterns because the exact values matter: some are chosen to
//! have trailing zeros, others are the low part of a sum.

/// Aligns a table to a cache line so that no vector load crosses one.
#[repr(C, align(64))]
pub(super) struct Aligned<T>(pub(super) T);

const fn f64_table<const N: usize>(bits: [u64; N]) -> Aligned<[f64; N]> {
    let mut table = [0.0; N];
    let mut i = 0;
    while i < N {
        table[i] = f64::from_bits(bits[i]);
        i += 1;
    }
    Aligned(table)
}

const fn f64_rows<const N: usize, const M: usize>(bits: [[u64; N]; M]) -> Aligned<[[f64; N]; M]> {
    let mut table = [[0.0; N]; M];
    let mut i = 0;
    while i < M {
        let mut j = 0;
        while j < N {
            table[i][j] = f64::from_bits(bits[i][j]);
            j += 1;
        }
        i += 1;
    }
    Aligned(table)
}

const fn f32_rows<const N: usize, const M: usize>(bits: [[u32; N]; M]) -> Aligned<[[f32; N]; M]> {
    let mut table = [[0.0; N]; M];
    let mut i = 0;
    while i < M {
        let mut j = 0;
        while j < N {
            table[i][j] = f32::from_bits(bits[i][j]);
            j += 1;
        }
        i += 1;
    }
    Aligned(table)
}

/// Swaps rows and columns.
const fn transpose<T: Copy, const N: usize, const M: usize>(
    rows: &Aligned<[[T; N]; M]>,
) -> Aligned<[[T; M]; N]> {
    let mut columns = [[rows.0[0][0]; M]; N];
    let mut i = 0;
    while i < M {
        let mut j = 0;
        while j < N {
            columns[j][i] = rows.0[i][j];
            j += 1;
        }
        i += 1;
    }
    Aligned(columns)
}

/// The leading bits of `2**(j/32)`.
#[rustfmt::skip]
pub(super) static EXP_TOP: Aligned<[f64; 32]> = f64_table([
    0x3ff0_0000_0000_0000, 0x3ff0_59b0_d315_8540, 0x3ff0_b558_6cf9_8900, 0x3ff1_1301_d012_5b40,
    0x3ff1_72b8_3c7d_5140, 0x3ff1_d487_3168_b980, 0x3ff2_387a_6e75_6200, 0x3ff2_9e9d_f51f_dec0,
    0x3ff3_06fe_0a31_b700, 0x3ff3_71a7_373a_a9c0, 0x3ff3_dea6_4c12_3400, 0x3ff4_4e08_6061_8900,
    0x3ff4_bfda_d536_2a00, 0x3ff5_342b_569d_4f80, 0x3ff5_ab07_dd48_5400, 0x3ff6_247e_b03a_5580,
    0x3ff6_a09e_667f_3bc0, 0x3ff7_1f75_e8ec_5f40, 0x3ff7_a114_73eb_0180, 0x3ff8_2589_994c_ce00,
    0x3ff8_ace5_422a_a0c0, 0x3ff9_3737_b0cd_c5c0, 0x3ff9_c491_82a3_f080, 0x3ffa_5503_b23e_2540,
    0x3ffa_e89f_995a_d380, 0x3ffb_7f76_f2fb_5e40, 0x3ffc_199b_dd85_5280, 0x3ffc_b720_dcef_9040,
    0x3ffd_5818_dcfb_a480, 0x3ffd_fc97_337b_9b40, 0x3ffe_a4af_a2a4_90c0, 0x3fff_5076_5b6e_4540,
]);

/// `2**(j/32) - EXP_TOP[j]`.
#[rustfmt::skip]
pub(super) static EXP_TAIL: Aligned<[f64; 32]> = f64_table([
    0x0000_0000_0000_0000, 0x3d0a_1d73_e2a4_75b4, 0x3cee_c531_7256_e308, 0x3cf0_a4eb_bf1a_ed93,
    0x3d0d_6e6f_be46_2876, 0x3d05_3c02_dc01_44c8, 0x3d0c_3360_fd6d_8e0b, 0x3d00_9612_e8af_ad12,
    0x3cf5_2de8_d5a4_6306, 0x3ce5_4e28_aa05_e8a9, 0x3d01_1ada_0911_f09f, 0x3d06_8189_b7a0_4ef8,
    0x3d03_8ea1_cbd7_f621, 0x3cbd_f0a8_3c49_d86a, 0x3d04_ac64_980a_8c8f, 0x3cd2_c7c3_e81b_f4b7,
    0x3ce9_2116_5f62_6cdd, 0x3d09_ee91_b879_7785, 0x3cdb_5f54_408f_db37, 0x3cf2_8acf_88af_ab35,
    0x3cfb_5ba7_c55a_192d, 0x3d02_7a28_0e1f_92a0, 0x3cf0_1c7c_46b0_71f3, 0x3cfc_8b42_4491_caf8,
    0x3d06_af43_9a68_bb99, 0x3cdb_aa9e_c206_ad4f, 0x3cfc_2220_cb12_a092, 0x3d04_8a81_e5e8_f4a5,
    0x3cdc_9768_16ba_d9b8, 0x3cfe_b968_cac3_9ed3, 0x3cf9_858f_73a1_8f5e, 0x3c99_d3e1_2dd8_a18b,
]);

/// The leading bits of `log(1 + j/64)`.
#[rustfmt::skip]
pub(super) static LOG_TOP: Aligned<[f64; 64]> = f64_table([
    0x0000_0000_0000_0000, 0x3f8f_c0a8_b100_0000, 0x3f9f_829b_0e78_0000, 0x3fa7_7458_f634_0000,
    0x3faf_0a30_c010_0000, 0x3fb3_41d7_961c_0000, 0x3fb6_f0d2_8ae6_0000, 0x3fba_926d_3a4a_0000,
    0x3fbe_2707_6e2a_0000, 0x3fc0_d77e_7cd1_0000, 0x3fc2_9552_f820_0000, 0x3fc4_4d2b_6ccb_0000,
    0x3fc5_ff30_70a8_0000, 0x3fc7_ab89_0211_0000, 0x3fc9_525a_9cf4_0000, 0x3fca_f3c9_4e81_0000,
    0x3fcc_8ff7_c79b_0000, 0x3fce_2707_6e2b_0000, 0x3fcf_b918_6d5e_0000, 0x3fd0_a324_e273_8000,
    0x3fd1_675c_abab_8000, 0x3fd2_2941_fbcf_8000, 0x3fd2_e8e2_bae1_0000, 0x3fd3_a64c_5569_8000,
    0x3fd4_618b_c21c_8000, 0x3fd5_1aad_872e_0000, 0x3fd5_d1bd_bf58_0000, 0x3fd6_86c8_1e9b_0000,
    0x3fd7_39d7_f6bc_0000, 0x3fd7_eaf8_3b82_8000, 0x3fd8_9a33_86c1_8000, 0x3fd9_4794_1c21_0000,
    0x3fd9_f323_ecbf_8000, 0x3fda_9cec_9a9a_0000, 0x3fdb_44f7_7bcc_8000, 0x3fdb_eb4d_9da7_0000,
    0x3fdc_8ff7_c79a_8000, 0x3fdd_32fe_7e01_0000, 0x3fdd_d46a_04c2_0000, 0x3fde_7442_61d6_8000,
    0x3fdf_128f_5faf_0000, 0x3fdf_af58_8f79_0000, 0x3fe0_2552_a5a5_c000, 0x3fe0_723e_5c1c_c000,
    0x3fe0_be72_e425_4000, 0x3fe1_09f3_9e2d_4000, 0x3fe1_54c3_d2f4_c000, 0x3fe1_9ee6_b467_c000,
    0x3fe1_e85f_5e70_4000, 0x3fe2_3130_d7be_c000, 0x3fe2_795e_1289_c000, 0x3fe2_c0e9_ed44_8000,
    0x3fe3_07d7_334f_0000, 0x3fe3_4e28_9d9d_0000, 0x3fe3_93e0_d356_4000, 0x3fe3_d902_6a71_4000,
    0x3fe4_1d8f_e846_8000, 0x3fe4_618b_c21c_4000, 0x3fe4_a4f8_5db0_4000, 0x3fe4_e7d8_11b7_4000,
    0x3fe5_2a2d_265b_c000, 0x3fe5_6bf9_d5b4_0000, 0x3fe5_ad40_4c35_8000, 0x3fe5_ee02_a924_0000,
]);

/// `log(1 + j/64) - LOG_TOP[j]`.
#[rustfmt::skip]
pub(super) static LOG_TAIL: Aligned<[f64; 64]> = f64_table([
    0x0000_0000_0000_0000, 0xbd5f_e0e1_8309_2c59, 0x3d29_8026_7c7e_09e4, 0xbd62_303b_9cb0_d5e1,
    0x3d66_2a66_17cc_9717, 0xbd47_17b6_b33e_44f8, 0xbd62_968c_836c_c8c2, 0x3d6a_ac6c_a17a_4554,
    0x3d6e_5cbd_3d50_fffc, 0xbd6c_69a6_5a23_a170, 0xbd35_b967_f447_1dfc, 0x3d6f_4799_f4f6_543e,
    0xbd6b_0b0d_e307_7d7e, 0xbd53_7b72_0e4a_694b, 0x3d65_ad1d_904c_1d4e, 0xbd60_0349_cc67_f9b2,
    0xbd69_7794_f689_f843, 0xbd3a_342c_2af0_003c, 0x3d5f_1546_aaa3_361c, 0x3d50_e35f_73f7_a018,
    0x3d63_0701_ce63_eab9, 0xbd3a_6976_f5eb_0963, 0x3d5d_309c_2cc9_1a85, 0xbd6d_0b1c_6865_1946,
    0xbd60_9ec1_7a42_6426, 0xbd3f_4bd8_db0a_7cc1, 0x3d43_94a1_1b1c_1ee4, 0x3d54_aec4_42be_1015,
    0xbd67_fcb1_8ed9_d603, 0x3d67_e1b2_59d2_f3da, 0xbd6e_d2a5_2c73_bf78, 0x3d56_faba_4cdd_147d,
    0x3d58_4bf2_b68d_766f, 0x3d40_931a_909f_ea5e, 0x3d4e_c519_7ddb_55d3, 0x3d5b_7bf7_861d_37ac,
    0x3d5a_21ac_25db_1ef3, 0xbd54_2a9e_2137_3414, 0xbd6d_afa0_8cec_adb1, 0x3d3e_1f8d_f68d_bcf3,
    0x3d3b_b2cd_720e_c44c, 0xbd49_c24c_a098_362b, 0x3d60_fec6_9c69_5d7f, 0x3d6f_404e_5796_3891,
    0xbd65_7d49_6768_44cc, 0x3d59_2dfb_c7d9_3617, 0x3d65_e9a9_8f33_a396, 0x3d52_dd98_b97b_aef0,
    0x3d1a_07bd_8b34_be7c, 0xbd17_afa4_392f_1ba7, 0xbd5d_ca29_0f81_8480, 0x3d5d_1772_f538_6374,
    0x3d60_be1f_b590_a1f5, 0xbd6e_2ce9_146d_271a, 0xbd65_e656_3bbd_9fc9, 0x3d66_faa4_0426_3d0b,
    0xbd5a_a337_3686_7a17, 0x3d6e_c27d_0b7b_37b3, 0xbd24_4fdd_840b_8591, 0x3d6b_b09c_b098_5646,
    0x3d46_abb9_df22_bc57, 0xbd58_cd7d_c73b_d194, 0x3d6f_2cfb_29aa_a5f0, 0x3d66_7570_0609_5fd2,
]);

/// One row per interval of `|x|`: the offset `b` and the coefficients `c0` to `c6` of the
/// polynomial in `|x| - b` that approximates `tanh(|x|)`.
#[rustfmt::skip]
pub(super) static TANH_F32: Aligned<[[f32; 8]; 32]> = f32_rows([
    [
        0x0000_0000, 0x0000_0000, 0x3f80_0000, 0xb034_3c7b, 0xbeaa_aaa5, 0xb76d_d6b9, 0x3e09_10e9, 0xbc0e_2f66,
    ],
    [
        0x3d70_0000, 0x3d6f_b9c9, 0x3f7f_1f84, 0xbd6e_e69d, 0xbeab_0612, 0xbe1c_276d, 0x4376_1143, 0x460b_da12,
    ],
    [
        0x3d90_0000, 0x3d8f_c35f, 0x3f7e_bd11, 0xbd8f_0da7, 0xbea7_f01f, 0x3c1d_cf2f, 0x4165_ecdc, 0x43d6_38ef,
    ],
    [
        0x3db0_0000, 0x3daf_9169, 0x3f7e_1e5f, 0xbdae_477d, 0xbea4_e120, 0x3dc1_a78d, 0xc190_f756, 0xc3e1_1c3e,
    ],
    [
        0x3dd0_0000, 0x3dcf_49ab, 0x3f7d_609f, 0xbdcd_2a1f, 0xbea3_87b7, 0x3d96_f985, 0xc08c_097d, 0xc2ba_a4e9,
    ],
    [
        0x3df0_0000, 0x3dee_e849, 0x3f7c_842d, 0xbdeb_a80d, 0xbea1_5962, 0x3da2_b61b, 0xc02b_a813, 0xc249_da2d,
    ],
    [
        0x3e10_0000, 0x3e0f_0ee8, 0x3f7b_00e5, 0xbe0c_443b, 0xbe9d_57f7, 0x3dc1_3397, 0xbf7f_6bda, 0xc185_9b82,
    ],
    [
        0x3e30_0000, 0x3e2e_4984, 0x3f78_9580, 0xbe29_3cf3, 0xbe97_6b5a, 0x3dd2_f670, 0x3f2b_1dc0, 0x40dd_5b57,
    ],
    [
        0x3e50_0000, 0x3e4d_2f8e, 0x3f75_b8ad, 0xbe44_f282, 0xbe90_230d, 0x3df4_8a0a, 0x3ece_105d, 0x4049_4640,
    ],
    [
        0x3e70_0000, 0x3e6b_b32e, 0x3f72_6fd9, 0xbe5f_3651, 0xbe88_0dff, 0x3e06_c5a8, 0x3f42_6a94, 0x40c7_30a8,
    ],
    [
        0x3e90_0000, 0x3e8c_51cd, 0x3f6c_c59b, 0xbe81_c7c0, 0xbe74_79b3, 0x3e1a_3aba, 0xbadb_0dc4, 0xbf0f_160e,
    ],
    [
        0x3eb0_0000, 0x3ea9_6163, 0x3f63_fb92, 0xbe96_d7ca, 0xbe4c_3d88, 0x3e27_c405, 0x3da4_3b17, 0x3e30_e76f,
    ],
    [
        0x3ed0_0000, 0x3ec5_43f1, 0x3f59_ff97, 0xbea7_fb8e, 0xbe21_2482, 0x3e2e_78d0, 0xbd51_ab88, 0xbea8_1387,
    ],
    [
        0x3ef0_0000, 0x3edf_d735, 0x3f4f_11d7, 0xbeb5_0e9e, 0xbdeb_8cba, 0x3e2c_3e44, 0xbcae_a23d, 0xbdb2_6a1c,
    ],
    [
        0x3f10_0000, 0x3f02_8438, 0x3f3d_7573, 0xbec1_2efe, 0xbd5e_78ad, 0x3e1d_3097, 0xbd3b_6d8d, 0xbd35_1e57,
    ],
    [
        0x3f30_0000, 0x3f18_abf0, 0x3f24_f360, 0xbec4_be92, 0x3c6b_5e6e, 0x3df4_a8f4, 0xbd6c_aaad, 0xbb4c_01a0,
    ],
    [
        0x3f50_0000, 0x3f2b_c480, 0x3f0c_bfe7, 0xbebc_e070, 0x3d83_9143, 0x3da3_8508, 0xbd79_5bed, 0x3c1d_7bfb,
    ],
    [
        0x3f70_0000, 0x3f3b_ec1c, 0x3eec_1a69, 0xbead_510e, 0x3dc2_1ee1, 0x3d31_416a, 0xbd5f_ddda, 0x3c72_2cd1,
    ],
    [
        0x3f90_0000, 0x3f4f_2e5b, 0x3eb0_a801, 0xbe8e_f7d6, 0x3de3_47af, 0x3b56_2657, 0xbd03_8f3b, 0x3c97_3f1c,
    ],
    [
        0x3fb0_0000, 0x3f61_3c53, 0x3e67_53a2, 0xbe4b_8704, 0x3dcb_ec96, 0xbcae_eac9, 0xbc1c_ad63, 0x3c33_a31b,
    ],
    [
        0x3fd0_0000, 0x3f6c_e37d, 0x3e13_2f1a, 0xbe08_3237, 0x3d99_ef2d, 0xbcce_9419, 0x3abb_4766, 0x3b86_2ef4,
    ],
    [
        0x3ff0_0000, 0x3f74_3c4f, 0x3db7_e7d3, 0xbdaf_7449, 0x3d54_2ea1, 0xbcaa_eac4, 0x3b95_f10b, 0x3a27_b3d0,
    ],
    [
        0x4010_0000, 0x3f7a_5feb, 0x3d32_0845, 0xbd2e_1ec4, 0x3cdd_e701, 0xbc49_e7d0, 0x3b82_5873, 0xba3b_5907,
    ],
    [
        0x4030_0000, 0x3f7d_ea85, 0x3c84_d3d4, 0xbc83_bf06, 0x3c2c_ca67, 0xbba7_1ddd, 0x3afa_ea66, 0xba0e_fc22,
    ],
    [
        0x4050_0000, 0x3f7f_3b3d, 0x3bc4_77b7, 0xbbc3_e0b5, 0x3b81_cb27, 0xbb00_3b0e, 0x3a49_f878, 0xb97f_9f0f,
    ],
    [
        0x4070_0000, 0x3f7f_b78c, 0x3b10_d3da, 0xbb10_aadc, 0x3ac0_73a1, 0xba3f_9a05, 0x3999_6bf3, 0xb8c8_af50,
    ],
    [
        0x4090_0000, 0x3f7f_efd4, 0x3a01_601e, 0xba01_57db, 0x39ac_3032, 0xb92c_08a7, 0x388f_3e6c, 0xb7bd_ddfb,
    ],
    [
        0x40b0_0000, 0x3f7f_fdd0, 0x388c_1a3b, 0xb88c_18f2, 0x383a_94d9, 0xb7ba_9232, 0x371b_b0e3, 0xb64f_2950,
    ],
    [
        0x40d0_0000, 0x3f7f_ffb4, 0x3717_b0da, 0xb717_b096, 0x36ca_081d, 0xb64a_0b0f, 0x35a8_a5e6, 0xb4e0_85b1,
    ],
    [
        0x40f0_0000, 0x3f7f_fff6, 0x35a4_3bce, 0xb5a4_3bae, 0x355a_bd4c, 0xb4da_c169, 0x3436_9b17, 0xb373_1dfa,
    ],
    [
        0x4110_0000, 0x3f7f_ffff, 0x3383_06c6, 0xb383_012c, 0x332b_3cb6, 0xb2ab_78ac, 0x3224_87b0, 0xb15a_1f04,
    ],
    [
        0x0000_0000, 0x3f80_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
    ],
]);

/// One row per interval of `|x|`: the offset `b` and the coefficients `c0` to `c16` of the
/// polynomial in `|x| - b` that approximates `tanh(|x|)`. The two zeros at the end round the
/// length up to a multiple of four.
#[rustfmt::skip]
pub(super) static TANH_F64: Aligned<[[f64; 20]; 16]> = f64_rows([
    [
        0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbbf0_b3ea_3fdf_aa19,
        0xbfd5_5555_5555_5555, 0xbce6_863e_e44e_d636, 0x3fc1_1111_1111_2ab5, 0xbda1_ea19_dddd_b3b4,
        0xbfab_a1ba_1990_520b, 0xbe35_1ca7_f096_011f, 0x3f96_64f9_4e6a_c14e, 0xbea8_c4c1_fd78_52fe,
        0xbf82_2404_577a_a9dd, 0xbefd_d99a_221e_d573, 0x3f6e_3be6_8942_3841, 0xbf2a_1306_713a_4f3a,
        0xbf55_d7e7_6dc5_6871, 0x3f35_e67a_b76a_26e7, 0, 0,
    ],
    [
        0x3fcc_0000_0000_0000, 0x3fcb_8fd0_416a_7c92, 0x3fee_842c_a3f0_8532, 0xbfca_48aa_eb53_bc21,
        0xbfd1_83af_c292_ba11, 0x3fc0_4dcd_0476_c75e, 0x3fb5_c19e_fdfc_08ad, 0xbfb0_b8df_995c_e4df,
        0xbf96_e37b_ba52_f6fc, 0x3f9e_aaf3_320c_3851, 0xbf94_d334_3bae_39dd, 0xbfcc_ce16_b104_6f13,
        0x403d_8b07_f7a8_2aa3, 0x4070_593a_3735_bab4, 0xc0d2_6351_1f5b_aac1, 0xc104_5e50_9116_b066,
        0x4152_8c38_809c_90c7, 0x4184_8ee0_627d_8206, 0, 0,
    ],
    [
        0x3fd4_0000_0000_0000, 0x3fd3_5f98_a0ea_650e, 0x3fed_1157_4af5_8f1b, 0xbfd1_9921_f432_9916,
        0xbfcc_1a4b_039c_9bfa, 0x3fc4_3d34_49a8_0f08, 0x3fa7_4c98_dc34_fbac, 0xbfb2_955c_f41e_8164,
        0x3ecf_f7df_1845_5399, 0x3f9c_f823_fe76_1fc1, 0xbf7b_c748_e60d_f843, 0xbf81_a16f_224b_b7b6,
        0xbf9f_44ab_92fb_ab0a, 0xbfcc_ab65_4e44_835e, 0x4016_9f73_b15e_be5c, 0x4041_fab9_2509_84ce,
        0xc076_d57f_b519_0b02, 0xc0a2_16d6_18b4_89ec, 0, 0,
    ],
    [
        0x3fdc_0000_0000_0000, 0x3fda_5729_ee48_8037, 0x3fea_945b_9c24_e4f9, 0xbfd5_e0f0_9bef_8011,
        0xbfc1_6e1e_6d8d_0be6, 0x3fc5_c26f_3699_b7e7, 0xbf79_0d6a_8eff_0a77, 0xbfaf_9d05_c309_f7c6,
        0x3f97_3628_34d3_3a4e, 0x3f90_2227_1754_ff1f, 0xbf8c_8937_2b43_ba85, 0xbf62_cbf0_0406_bc09,
        0x3fb2_eac6_0447_3d6a, 0x3fd1_3ed8_0037_dbac, 0xc025_c1dd_41cd_6cb5, 0xc045_8d09_0ec3_de95,
        0x4085_f09f_888f_8ada, 0x40a5_b891_07c8_af4f, 0, 0,
    ],
    [
        0x3fe4_0000_0000_0000, 0x3fe1_bf47_eabb_8f95, 0x3fe6_284c_3374_f815, 0xbfd8_93b5_9c35_c882,
        0xbf92_426c_751e_48a2, 0x3fc1_a686_f6ab_2533, 0xbfac_3c02_1789_a786, 0xbf98_7d27_ccff_4291,
        0x3f9e_7f83_8018_4b45, 0xbf73_1fe7_7c9c_60af, 0xbf81_29a0_92de_747a, 0x3f75_b29b_b02c_f69b,
        0x3f45_f87d_903a_aac8, 0xbf60_45b9_076c_c487, 0xbf58_fd89_fe05_e0d1, 0xbf74_949d_6011_3d63,
        0x3fa2_4633_2a2f_cba5, 0x3fb6_9d83_7452_0eda, 0, 0,
    ],
    [
        0x3fec_0000_0000_0000, 0x3fe6_8665_0b8c_2015, 0x3fe0_2500_a09f_8d6e, 0xbfd6_ba7c_b757_6538,
        0x3fb4_f152_b2ba_d124, 0x3faf_203c_316c_e730, 0xbfae_2196_b732_6859, 0x3f8b_2ca6_2572_b098,
        0x3f86_9543_e7c4_20d4, 0xbf84_a604_6865_ec7d, 0x3f60_c85b_4d53_8746, 0x3f60_7df0_f9f9_0c17,
        0xbf5e_1046_7103_6300, 0x3f20_85ee_7e8a_c170, 0x3f73_f7af_01d5_af7a, 0x3f7c_9fd6_200d_0ade,
        0xbfb2_9d85_1a89_6fcd, 0xbfbd_ed51_9f98_1716, 0, 0,
    ],
    [
        0x3ff4_0000_0000_0000, 0x3feb_2523_bb6b_2dee, 0x3fd1_f251_31e3_a8c0, 0xbfce_7291_743d_7555,
        0x3fbb_ba40_cbef_72be, 0xbf89_c7a0_2788_557c, 0xbf93_a7a0_11ff_8c2a, 0x3f8f_1cf6_c7f5_b00a,
        0xbf73_26bd_4914_222a, 0xbf4c_a3f1_f2b9_192b, 0x3f5b_e939_2199_ec18, 0xbf4b_852a_6e07_58d5,
        0x3f19_bc98_ddf0_f340, 0x3f23_5246_2261_0430, 0xbf1e_40bd_ead1_7e6b, 0x3f02_cd40_e0ad_0a9f,
        0x3ed9_065a_e369_b212, 0xbef0_2d28_8b5b_3371, 0, 0,
    ],
    [
        0x3ffc_0000_0000_0000, 0x3fee_1fbf_97e3_3527, 0x3fbd_22ca_1c24_a139, 0xbfbb_6d85_a01e_fb80,
        0x3fb0_1ba0_38be_6a3d, 0xbf98_157e_26e0_d541, 0x3f6e_4709_c7e8_430e, 0x3f60_3798_11e4_3dd5,
        0xbf5f_c15b_0a9d_98fa, 0x3f4c_77de_e0af_d227, 0xbf2a_0c68_a448_9f10, 0xbf00_78c6_3d1b_8445,
        0x3f0d_4304_bc92_46e8, 0xbeff_12a6_6269_11b4, 0x3ee2_24cd_6c45_13e5, 0xbe85_8ab8_e019_f311,
        0xbeb8_e1ba_4c98_a030, 0x3eb2_9098_1209_c1a6, 0, 0,
    ],
    [
        0x4004_0000_0000_0000, 0x3fef_9258_260a_71c2, 0x3f9b_3afe_1fba_5c76, 0xbf9a_ddae_58c7_141a,
        0x3f91_6df4_4871_efc8, 0xbf80_7b55_c1c7_d278, 0x3f67_682a_fa61_1151, 0xbf47_9382_6f78_537e,
        0x3f14_cffc_fa69_fbb6, 0x3f04_055b_ce68_597a, 0xbf00_4626_01dc_2faa, 0x3eec_12ea_dd55_be7a,
        0xbed1_3c41_5f7b_9d41, 0x3eab_9008_bca4_08af, 0xbe24_b645_e68e_eaa3, 0xbe79_2fa6_323b_7cf8,
        0x3e6f_fd07_66ad_4016, 0xbe56_7e92_4bf5_ff6e, 0, 0,
    ],
    [
        0x400c_0000_0000_0000, 0x3fef_f112_c63a_9077, 0x3f6d_d37d_19b2_2b21, 0xbf6d_c593_76c7_aa19,
        0x3f63_c686_9dfc_8870, 0xbf53_a18d_5843_190f, 0x3f3e_f2ee_7771_7cbf, 0xbf24_0569_5e36_240f,
        0x3f05_7e48_e5b7_9d10, 0xbee2_bf0c_b4a7_1647, 0x3eb7_b6a2_19de_a9f4, 0xbe6f_a600_f593_181b,
        0xbe72_2b8d_9720_cdb0, 0x3e63_4df7_1865_f620, 0xbe4a_bfeb_fb72_bc83, 0x3e2d_f04d_6787_6402,
        0xbe0c_63c2_9f50_5f5b, 0x3de3_f7f7_de6b_0eb6, 0, 0,
    ],
    [
        0x4014_0000_0000_0000, 0x3fef_ff41_9668_df11, 0x3f27_ccec_13a9_ef96, 0xbf27_cc5e_7467_7410,
        0x3f1f_b9ae_f915_d828, 0xbf0f_b6bb_c89b_1a5b, 0x3ef9_5a44_82f1_80b7, 0xbee0_e08d_e39c_e756,
        0x3ec3_3b66_d7d7_7264, 0xbea3_1eaa_fe73_efd5, 0x3e80_cbcc_8d4c_5c8a, 0xbe5a_3c93_5dce_3f7d,
        0x3e32_2666_d739_bec0, 0xbe05_bb1b_cf83_ca73, 0x3dd5_1c38_f869_5ed3, 0xbd95_c72b_e95e_4d2c,
        0xbd7f_ab21_6b9e_0e49, 0x3d69_ed18_bae3_ebbc, 0, 0,
    ],
    [
        0x401c_0000_0000_0000, 0x3fef_fffc_8327_50f2, 0x3ecb_e6c3_f332_50ae, 0xbecb_e6c0_e8b4_cc87,
        0x3ec2_99d1_e27c_6e11, 0xbeb2_99c9_c684_a963, 0x3e9d_c2c2_7da3_b603, 0xbe83_d709_ba5f_714e,
        0x3e66_ac4e_578b_9b10, 0xbe46_abb0_2c43_68ed, 0x3e24_25bb_231a_5e29, 0xbe00_1c6d_95e3_ae96,
        0x3dd7_6a55_3d7e_7918, 0xbdaf_2ac1_43fb_6762, 0x3d83_13ac_38c6_832b, 0xbd55_a89c_3020_3106,
        0x3d28_26b6_2056_aa27, 0xbcf7_534c_4f3d_fa71, 0, 0,
    ],
    [
        0x4024_0000_0000_0000, 0x3fef_ffff_fdc9_6f35, 0x3e41_b486_5394_f75f, 0xbe41_b486_526b_0565,
        0x3e37_9b5d_dcca_334c, 0xbe27_9b5d_d4fb_3d01, 0x3e12_e2af_d9f7_433e, 0xbdf9_2e3f_c5ee_63e0,
        0x3ddc_c74b_8d3d_5c42, 0xbdbc_c749_ca80_79dd, 0x3d99_92a4_beac_8662, 0xbd74_755a_00ea_1fd3,
        0x3d4d_e0fa_5941_6a39, 0xbd23_eae5_2a3d_bf57, 0x3cf7_7879_3562_6685, 0xbcca_d6b3_bb9e_ff65,
        0x3ca3_13e3_1762_f523, 0xbc73_0b73_f1ea_ff20, 0, 0,
    ],
    [
        0x402c_0000_0000_0000, 0x3fef_ffff_ffff_cf58, 0x3d88_53f0_1bda_5f28, 0xbd88_53f0_1bef_63a4,
        0x3d80_37f5_7bc6_2c9a, 0xbd70_37f5_7ae7_2aa6, 0x3d59_f320_3486_79ba, 0xbd41_4cc0_30f2_110e,
        0x3d23_c589_137f_92b4, 0xbd03_c588_3836_b9d2, 0x3ce1_91ba_5ed3_fb67, 0xbcbc_1c6c_063b_b7ac,
        0x3c94_8716_cf36_81b4, 0xbc6b_5e3e_9ca0_955e, 0x3c40_1ffc_49c6_bc29, 0xbc12_705c_cd3d_d884,
        0x3bea_37aa_2189_5319, 0xbbba_2cff_8135_d462, 0, 0,
    ],
    [
        0x4034_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x3c73_953c_0197_ef58, 0xbc73_955b_e519_be31,
        0x3c6a_2d4b_50a2_cff7, 0xbc5a_2ca2_bba7_8e86, 0x3c44_b61d_9bbc_c940, 0xbc2b_a022_e8d8_2a87,
        0x3c10_7f8e_2c87_07a1, 0xbbf0_7a54_1626_4aec, 0x3bc8_9245_0bad_44c4, 0xbba3_be9a_4460_fe00,
        0x3b87_3f9f_2d2f_da99, 0xbb5e_ca68_e2c1_ba2e, 0xbabf_0b21_acfa_52ab, 0xba8e_0a4c_47ae_75f5,
        0x3ae5_c7f1_fd87_1496, 0xbab5_a71b_5f7d_9035, 0, 0,
    ],
    [
        0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000,
        0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000,
        0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000,
        0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000,
        0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0, 0,
    ],
]);

/// The columns of [`TANH_F32`].
#[cfg(target_arch = "x86_64")]
pub(super) static TANH_F32_COLUMNS: Aligned<[[f32; 32]; 8]> = transpose(&TANH_F32);

/// The columns of [`TANH_F64`].
#[cfg(target_arch = "x86_64")]
pub(super) static TANH_F64_COLUMNS: Aligned<[[f64; 16]; 20]> = transpose(&TANH_F64);

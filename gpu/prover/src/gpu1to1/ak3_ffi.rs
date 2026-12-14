//! FFI of `cuda/1to1/s2ak3_e3.cu`; rc -10 stream, -11 params, -12 null.

use std::ffi::c_void;

unsafe extern "C" {
    pub(crate) fn zkml_1to1_ak3_clear_error() -> i32;
    pub(crate) fn zkml_1to1_ak3_scrub(p: *mut c_void, bytes: u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3_scrub_async(p: *mut c_void, bytes: u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3_scrub_sync(st: *mut c_void, bytes: u64, blocks: u32) -> i32;
    pub(crate) fn zkml_1to1_ak3_log(on: i32) -> i32;
    pub(crate) fn zkml_1to1_ak3_log_read(out: *mut u32, cap: u64, held: *mut u64) -> i32;
    pub(crate) fn zkml_1to1_ak3_eq(z: *const u64, n: u32, skip: u32, out: *mut u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3_lift(b: *const u64, n: u64, out: *mut u64, err: *mut u32, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3_affine(
        a: *const u64,
        s1: *const u64,
        v1: *const u64,
        s2: *const u64,
        v2: *const u64,
        n: u64,
        out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_lincomb(
        tabs: *const *const u64,
        coefs: *const u64,
        k: u32,
        n: u64,
        accumulate: i32,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_sc_round_partials(
        tabs: *const u64,
        len: u64,
        ntab: u32,
        prog: *const u64,
        nmono: u32,
        d: u32,
        partials: *mut u64,
        out_grid: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_sc_round(
        tabs: *const u64,
        len: u64,
        ntab: u32,
        prog: *const u64,
        nmono: u32,
        d: u32,
        partials: *mut u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_sc_round_plan(
        tabs: *const u64,
        len: u64,
        ntab: u32,
        prog_dev: *const u64,
        prog_host: *const u64,
        nmono: u32,
        d: u32,
        partials: *mut u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_fold_sc_round_plan(
        in_tabs: *const u64,
        out_tabs: *mut u64,
        len: u64,
        ntab: u32,
        r: *const u64,
        prog_dev: *const u64,
        prog_host: *const u64,
        nmono: u32,
        d: u32,
        partials: *mut u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_dot(
        e: *const u64,
        b: *const u64,
        stride: u32,
        n: u64,
        partials: *mut u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_fold(
        input: *const u64,
        len: u64,
        ntab: u32,
        r: *const u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_ft_up(lv: *const u64, nt: u32, hj: u64, out: *mut u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3_ft_split(lv: *const u64, nt: u32, hj: u64, tabs: *mut u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3_push(
        e: *const u64,
        idx: *const u64,
        n: u64,
        m: u64,
        acc: *mut u64,
        out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_push_fold(
        e: *const u64,
        idx: *const u64,
        n: u64,
        m: u64,
        beta: *const u64,
        acc: *mut u64,
        out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_push_acc(
        e: *const u64,
        idx: *const u64,
        n: u64,
        m: u64,
        beta: *const u64,
        acc: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_push_fin(acc: *const u64, m: u64, out: *mut u64, st: *mut c_void) -> i32;
    // cuda/1to1/s2ak3_tx.cu (GPU-TX2): the device transcript round and its fold.
    pub(crate) fn zkml_1to1_ak3_tx_keys(out96: *mut u8) -> i32;
    pub(crate) fn zkml_1to1_ak3_tx_round(
        keys96: *const u8,
        state: *mut c_void,
        tr: *const u8,
        trn: u32,
        tc: *const u8,
        tcn: u32,
        poly: *const u64,
        nw: u32,
        chal: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_final_tx_round(
        partials: *const u64,
        nblocks: u32,
        d: u32,
        keys96: *const u8,
        state: *mut c_void,
        tr: *const u8,
        trn: u32,
        tc: *const u8,
        tcn: u32,
        out: *mut u64,
        chal: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_tail_loop(
        buf0: *mut u64,
        buf1: *mut u64,
        l0: u64,
        ntab: u32,
        prog: *const u64,
        nmono: u32,
        d: u32,
        keys96: *const u8,
        state: *mut c_void,
        tr: *const u8,
        trn: u32,
        tc: *const u8,
        tcn: u32,
        rlog: *mut u64,
        chals: *mut u64,
        finals: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3_fold_dev(
        input: *const u64,
        len: u64,
        ntab: u32,
        rd: *const u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    // cuda/1to1/ak3_exp_fast.cu: specialized constant-flow exp sumcheck & factored MLE.
    pub(crate) fn zkml_1to1_expf_split_dot(
        sub: *const u64,
        nr: u32,
        nc: u32,
        w: *const u64,
        e: *const u64,
        e_r: *mut u64,
        e_c: *mut u64,
        partials: *mut u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_mle3_dot(
        pt: *const u64,
        nr: u32,
        nc: u32,
        b0: *const u64,
        b1: *const u64,
        b2: *const u64,
        e_r: *mut u64,
        e_c: *mut u64,
        partials: *mut u64,
        out3: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_init_pub(
        sub: *const u64,
        theta: *const u64,
        tau: *const u64,
        w: *const u64,
        nr: u32,
        nc: u32,
        e_sub_r: *mut u64,
        e_theta_r: *mut u64,
        e_tau_r: *mut u64,
        e_sub_c: *mut u64,
        e_tau_c: *mut u64,
        mm_bnd: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_r0(
        buf_a: *const u64,
        d_lo: *const u64,
        d_hi: *const u64,
        d_att: *const u64,
        nr: u32,
        nc: u32,
        row_lo: u64,
        two_lb: u64,
        bt_w: *const u64,
        sub0: *const u64,
        tau0: *const u64,
        e_sub_r: *const u64,
        e_theta_r: *const u64,
        e_tau_r: *const u64,
        e_sub_c: *const u64,
        e_tau_c: *const u64,
        partials: *mut u64,
        d_out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_col_round(
        src: *const u64,
        dst: *mut u64,
        d_lo: *const u64,
        d_hi: *const u64,
        d_att: *const u64,
        nr: u32,
        nc: u32,
        j: u32,
        row_lo: u64,
        two_lb: u64,
        r_prev: *const u64,
        sub_scale: *const u64,
        tau_scale: *const u64,
        bt_w: *const u64,
        sub_j: *const u64,
        tau_j: *const u64,
        e_sub_r: *const u64,
        e_theta_r: *const u64,
        e_tau_r: *const u64,
        e_sub_c: *const u64,
        e_tau_c: *const u64,
        mm_bnd: *const u64,
        partials: *mut u64,
        d_out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_col_pub_step(
        j: u32,
        nr: u32,
        nc: u32,
        row_lo: u64,
        rho: *const u64,
        sub_scale_new: *const u64,
        tau_scale_new: *const u64,
        mm_src: *const u64,
        mm_dst: *mut u64,
        sub_c_src: *const u64,
        sub_c_dst: *mut u64,
        tau_c_src: *const u64,
        tau_c_dst: *mut u64,
        e_sub_r: *const u64,
        e_theta_r: *const u64,
        e_tau_r: *const u64,
        s0_row: *mut u64,
        s1_row: *mut u64,
        s6_row: *mut u64,
        s9_row: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_row_round(
        src: *const u64,
        dst: *mut u64,
        pub_src: *const u64,
        pub_dst: *mut u64,
        len_j: u32,
        pub_stride: u32,
        fold_pub: u32,
        two_lb: u64,
        r_prev: *const u64,
        bt_w: *const u64,
        d_out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_finals_smax(
        src: *const u64,
        r_last: *const u64,
        smax: *const u64,
        rho_r: *const u64,
        nr: u32,
        d_out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_expf_pin_alloc(nwords: u32, out_ptr: *mut *mut u64) -> i32;
    pub(crate) fn zkml_1to1_expf_pin_free(ptr: *mut u64, nwords: u32) -> i32;
    pub(crate) fn zkml_1to1_expf_d2h_sync(
        d_src: *const u64,
        h_dst: *mut u64,
        h_pin: *mut u64,
        nwords: u32,
        st: *mut c_void,
    ) -> i32;
}

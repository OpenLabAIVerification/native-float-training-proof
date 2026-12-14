//! C2' parameters, the UD query rule and the round schedule.
//!
//! Settled point (`INT/c2p_params.md`): m = 64 (k0 = 6), rate 1/4 in round 0,
//! then k = 4 folds at rate 1/8 (capped) down to a 2^9 final message; UD,
//! 128 bits per round, no PoW, no OOD: 189 + 4 x 155 = 809 queries at n = 2^31.

use super::gl::TWO_ADICITY;

/// Decoding regime of the proximity tests (the WHIR reference's names).
/// v1.3.1 10.7 fixes `Unique`, so it is not on the T1 wire; the reference has
/// only the UD query rule and refuses any other regime before T1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    Unique,
    Johnson,
    Capacity,
}

/// Opening parameters (v1.3.1 10.7 `Params`); in `PD` from the C2' exit.
/// Outside tests the only value is [`Params::SETTLED`] (RT v1.3.1 YELLOW-4):
/// the fields are private and the other constructors are `cfg(test)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// log2 inverse rate of every round-0 (base) tree.
    log_inv_rate0: u32,
    /// log2 inverse rate of every tail oracle (the cap).
    log_inv_rate_tail: u32,
    /// Fold factor k of the tail rounds (variables per round).
    fold: u32,
    /// Stop when the message has at most this many variables.
    final_log: u32,
    /// Bits per round (UD query rule).
    sec_bits: u32,
    /// Out-of-domain samples per committed tail oracle (0 at UD).
    ood: u32,
    /// Not in [`Params::bytes`]: only `Unique` passes [`schedule`].
    regime: Regime,
}

impl Params {
    /// The settled point.
    pub const SETTLED: Params = Params {
        log_inv_rate0: 2,
        log_inv_rate_tail: 3,
        fold: 4,
        final_log: 9,
        sec_bits: 128,
        ood: 0,
        regime: Regime::Unique,
    };

    pub fn rate0(&self) -> u32 {
        self.log_inv_rate0
    }
    pub fn rate_tail(&self) -> u32 {
        self.log_inv_rate_tail
    }
    pub fn fold(&self) -> u32 {
        self.fold
    }
    pub fn final_log(&self) -> u32 {
        self.final_log
    }
    pub fn sec_bits(&self) -> u32 {
        self.sec_bits
    }
    pub fn ood(&self) -> u32 {
        self.ood
    }
    pub fn regime(&self) -> Regime {
        self.regime
    }

    pub fn t0(&self) -> u32 {
        ud_queries(self.log_inv_rate0, self.sec_bits)
    }

    pub fn t_tail(&self) -> u32 {
        ud_queries(self.log_inv_rate_tail, self.sec_bits)
    }

    /// The canonical parameter bytes (absorbed in `c2p/open`): 6 u32.
    pub fn bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(16);
        for x in [
            self.log_inv_rate0,
            self.log_inv_rate_tail,
            self.fold,
            self.final_log,
            self.sec_bits,
            self.ood,
        ] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }
}

/// Small and test parameters; production code cannot reach them.
#[cfg(test)]
impl Params {
    pub fn with_final_log(self, final_log: u32) -> Params {
        Params { final_log, ..self }
    }
    pub fn with_ood(self, ood: u32) -> Params {
        Params { ood, ..self }
    }
    pub fn with_regime(self, regime: Regime) -> Params {
        Params { regime, ..self }
    }
    pub fn with_sec_bits(self, sec_bits: u32) -> Params {
        Params { sec_bits, ..self }
    }
    pub fn with_rate_tail(self, log_inv_rate_tail: u32) -> Params {
        Params { log_inv_rate_tail, ..self }
    }
}

/// UD queries: least `t` with `t * -log2((1 + rho) / 2) >= bits`.
pub fn ud_queries(log_inv_rate: u32, bits: u32) -> u32 {
    let rho = (-(log_inv_rate as f64)).exp2();
    let per = -((1.0 + rho) / 2.0).log2();
    (bits as f64 / per).ceil() as u32
}

/// 1 tail oracle: a 2^fold-interleaved code of the `msg`-variable message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tail {
    /// Variables of the message this oracle encodes.
    pub msg: u32,
    /// log2 of its leaf count (= its row-code domain).
    pub leaf_log: u32,
}

/// The rounds of 1 opening whose largest row has `ell` message variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub ell: u32,
    /// log2 of the round-0 leaf count.
    pub base_leaf_log: u32,
    pub tails: Vec<Tail>,
    /// Variables of the final message (sent in the clear).
    pub final_msg: u32,
    pub t0: u32,
    pub t_tail: u32,
}

impl Schedule {
    pub fn queries(&self) -> u32 {
        self.t0 + self.t_tail * self.tails.len() as u32
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamError {
    /// A rate, fold or stop rule outside the supported range.
    BadParams(&'static str),
    /// An RS oracle domain over 2^32 (v1.3 item 7).
    OverTwoAdicity { oracle: &'static str, log_size: u32 },
}

/// The schedule, or a refusal. Domain size counted as in `c2p_derive.py`
/// S3: round 0 `2^(ell + rate0)`, tail `2^(msg + rate_tail)`.
pub fn schedule(ell: u32, p: &Params) -> Result<Schedule, ParamError> {
    if p.regime != Regime::Unique {
        return Err(ParamError::BadParams("only Unique decoding has a query rule here"));
    }
    if p.log_inv_rate0 == 0 || p.log_inv_rate_tail == 0 {
        return Err(ParamError::BadParams("rate 1 has no distance"));
    }
    if p.fold == 0 || p.fold > 8 {
        return Err(ParamError::BadParams("fold must be 1..8"));
    }
    if p.final_log + 1 < p.fold {
        return Err(ParamError::BadParams("final_log + 1 < fold leaves a short tail"));
    }
    if p.sec_bits == 0 || p.sec_bits > 256 {
        return Err(ParamError::BadParams("sec_bits must be 1..256"));
    }
    if ell + p.log_inv_rate0 > TWO_ADICITY {
        return Err(ParamError::OverTwoAdicity { oracle: "round 0", log_size: ell + p.log_inv_rate0 });
    }
    let mut tails = Vec::new();
    let mut msg = ell;
    while msg > p.final_log {
        let size = msg + p.log_inv_rate_tail;
        if size > TWO_ADICITY {
            return Err(ParamError::OverTwoAdicity { oracle: "tail", log_size: size });
        }
        tails.push(Tail { msg, leaf_log: size - p.fold });
        msg -= p.fold;
    }
    Ok(Schedule {
        ell,
        base_leaf_log: ell + p.log_inv_rate0,
        tails,
        final_msg: msg,
        t0: p.t0(),
        t_tail: p.t_tail(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settled_point_has_809_queries_and_fits_2_adicity() {
        let p = Params::SETTLED;
        assert_eq!((p.t0(), p.t_tail()), (189, 155));
        let s = schedule(25, &p).unwrap();
        assert_eq!(s.base_leaf_log, 27);
        let tails: Vec<(u32, u32)> = s.tails.iter().map(|t| (t.msg, t.leaf_log)).collect();
        assert_eq!(tails, vec![(25, 24), (21, 20), (17, 16), (13, 12)]);
        assert_eq!(s.final_msg, 9);
        assert_eq!(s.queries(), 809);
        assert_eq!(ud_queries(1, 128), 309, "rate 1/2");
    }

    #[test]
    fn schedules_over_2_to_the_32_are_refused() {
        // v1.3 item 7: n 2^33, m 16, a 2^-5 tail rate (Stepping): g1 is 2^34.
        let p = Params::SETTLED;
        assert!(matches!(schedule(31, &p), Err(ParamError::OverTwoAdicity { log_size: 33, .. })));
        assert!(schedule(29, &p).is_ok(), "n = 2^33 at m = 16 with the cap");
        let stepping_like = Params { log_inv_rate_tail: 5, ..p };
        assert!(matches!(
            schedule(29, &stepping_like),
            Err(ParamError::OverTwoAdicity { oracle: "tail", log_size: 34 })
        ));
        assert!(schedule(10, &Params { fold: 0, ..p }).is_err());
        assert!(schedule(10, &Params { final_log: 1, ..p }).is_err());
    }
}

//! Explicit pathless native multiproof adapter for committed-inverse byte v1.
//! The algebraic statement, roots, masks, field messages, query occurrences and
//! transcript are identical. Only Merkle authentication representation changes.
use super::*;
use crate::adamw_native_private_pcs::multiproof as native;

const MAGIC: &[u8; 8] = b"AWCINM01";
pub const PROFILE: &str = "committed-inverse-byte-v1-native-multiproof-v1";
#[derive(Clone)]
pub struct Proof {
    /// Native response fields retain all leaf/value/nonce occurrences in order;
    /// their three expanded per-query paths are required empty by native verify.
    pub inner: super::Proof,
    pub frontiers: [Vec<native::Frontiers>; 3],
}
fn roots(st: &Statement, p: &super::Proof) -> [Vec<Root>; 3] {
    [
        vec![p.mask.clone()],
        vec![st.query_root.clone(), p.inverses.clone(), p.mask.clone()],
        vec![p.inverses.clone(), p.multiplicities.clone()],
    ]
}
/// Checked conversion consumes the existing proof and spends no native opens.
/// It authenticates legacy paths for conversion, not the full inverse relation.
pub fn from_legacy(st: &Statement, mut p: super::Proof) -> Result<Proof, Error> {
    validate_inventory(st, &p)?;
    let roots = roots(st, &p);
    let cube = native::from_legacy(&roots[0], &p.mask_sum_open).map_err(|_| Error::Commitment)?;
    let terminal =
        native::from_legacy(&roots[1], &p.terminal_open).map_err(|_| Error::Commitment)?;
    let balance = native::from_legacy(&roots[2], &p.balance_open).map_err(|_| Error::Commitment)?;
    p.mask_sum_open = cube.data;
    p.terminal_open = terminal.data;
    p.balance_open = balance.data;
    Ok(Proof {
        inner: p,
        frontiers: [cube.frontiers, terminal.frontiers, balance.frontiers],
    })
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    super::verify_core(
        st,
        &p.inner,
        None,
        |roots, forms, claim, context, opening, t, index| {
            native::verify_parts(
                roots,
                forms,
                claim,
                context,
                opening,
                &p.frontiers[index],
                t,
            )
        },
    )
}
pub fn opening_charges(st: &Statement, p: &Proof) -> Result<Vec<(Root, usize)>, Error> {
    super::opening_charges(st, &p.inner)
}
pub fn to_bytes(st: &Statement, p: &Proof) -> Result<Vec<u8>, WireError> {
    validate_inventory(st, &p.inner).map_err(|_| WireError::NonCanonical)?;
    let mut out = MAGIC.to_vec();
    let q = &p.inner;
    for r in [&q.multiplicities, &q.inverses, &q.mask] {
        old::put_root(&mut out, r)
    }
    put_e(&mut out, q.mask_sum);
    wire::put_len(&mut out, q.sumcheck.rounds.len());
    for round in &q.sumcheck.rounds {
        wire::put_len(&mut out, round.len());
        for &x in round {
            put_e(&mut out, x)
        }
    }
    for x in [q.masked_query, q.masked_inverse, q.additive_at] {
        put_e(&mut out, x)
    }
    let rs = roots(st, q);
    for (index, data) in [&q.mask_sum_open, &q.terminal_open, &q.balance_open]
        .into_iter()
        .enumerate()
    {
        // Borrowed native encoder avoids cloning data or rebuilding expanded paths.
        let bytes = native::to_bytes_parts(&rs[index], data, &p.frontiers[index])?;
        wire::put_bytes(&mut out, &bytes);
    }
    if out.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    Ok(out)
}
pub fn from_bytes(st: &Statement, bytes: &[u8]) -> Result<Proof, WireError> {
    let n = variables(st).map_err(|_| WireError::NonCanonical)?;
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != MAGIC {
        return Err(WireError::BadFraming);
    }
    let multiplicities = old::get_root(&mut r)?;
    let inverses = old::get_root(&mut r)?;
    let mask = old::get_root(&mut r)?;
    let mask_sum = get_e(&mut r)?;
    if old::bounded_len(&mut r, MAX_QUERY_VARIABLES, 8 + (DEGREE + 1) * 16)? != n {
        return Err(WireError::BadLength);
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        if old::bounded_len(&mut r, DEGREE + 1, 16)? != DEGREE + 1 {
            return Err(WireError::BadLength);
        }
        rounds.push(
            (0..=DEGREE)
                .map(|_| get_e(&mut r))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let masked_query = get_e(&mut r)?;
    let masked_inverse = get_e(&mut r)?;
    let additive_at = get_e(&mut r)?;
    let empty = || pcs::Proof { responses: vec![] };
    let mut q = super::Proof {
        multiplicities,
        inverses,
        mask,
        mask_sum,
        mask_sum_open: empty(),
        sumcheck: sc::Proof { rounds },
        masked_query,
        masked_inverse,
        additive_at,
        terminal_open: empty(),
        balance_open: empty(),
    };
    let rs = roots(st, &q);
    let mut opens = Vec::with_capacity(3);
    for expected in &rs {
        let n = old::bounded_len(&mut r, native::MAX_PACKET_BYTES, 1)?;
        opens.push(native::from_bytes(expected, r.take(n)?)?);
    }
    r.finish()?;
    let [cube, terminal, balance]: [native::Proof; 3] =
        opens.try_into().map_err(|_| WireError::BadLength)?;
    q.mask_sum_open = cube.data;
    q.terminal_open = terminal.data;
    q.balance_open = balance.data;
    let p = Proof {
        inner: q,
        frontiers: [cube.frontiers, terminal.frontiers, balance.frontiers],
    };
    validate_inventory(st, &p.inner).map_err(|_| WireError::NonCanonical)?;
    Ok(p)
}

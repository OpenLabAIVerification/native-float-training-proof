//! Launch plan of an in-place fold of the AK3 tables (host model, no device
//! call). Units are entries: a table has `len` entries before the fold and
//! `h = len / 2` after it; source table `k` is at `[k len, (k + 1) len)` and
//! its target at `[k h, (k + 1) h)`.

/// Slot groups `[a, b)` of the first in-place fold, after table 0, in launch
/// order. Group `[a, b)` reads `[2 a h, 2 b h)` and writes `[a h, b h)`.
/// `b <= 2 a`: the target ends at or before its own source, and it lies in the
/// source of tables below `a`, which earlier launches have read. Table 0 is
/// not in the list: its target is its own lower half (it goes through a
/// scratch).
pub fn fold_waves(ntab: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut a = 1usize;
    while a < ntab {
        let b = a.saturating_mul(2).min(ntab);
        v.push((a, b));
        a = b;
    }
    v
}

/// Target offset of a later in-place fold: the half of the buffer (`mid`
/// entries each) that does not hold the tables. `None` when the `ntab` tables
/// of `len` entries at `off` are not inside one half.
pub fn other_half(off: usize, mid: usize, ntab: usize, len: usize) -> Option<usize> {
    let used = ntab.checked_mul(len)?;
    if mid == 0 || used > mid || (off != 0 && off != mid) {
        return None;
    }
    Some(if off == 0 { mid } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Replays the first in-place fold on half-table units: table `k` reads
    /// units `2 k` and `2 k + 1` and writes unit `k`. Table 0 goes to a
    /// scratch and is copied to unit 0 before the groups. A launch reads and
    /// writes at the same time, and launches run in order.
    fn replay(ntab: usize, plan: &[(usize, usize)]) -> Result<usize, String> {
        // live[u]: unit u is source data that no launch has read yet.
        let mut live = vec![true; 2 * ntab];
        let mut out: Vec<Option<usize>> = vec![None; 2 * ntab];
        let mut done = vec![false; ntab];
        // Table 0 into the scratch, then the scratch into unit 0.
        live[0] = false;
        live[1] = false;
        out[0] = Some(0);
        done[0] = true;
        let mut launches = 2;
        for &(a, b) in plan {
            if a == 0 || a >= b || b > ntab {
                return Err(format!("group [{a}, {b}) of {ntab} tables"));
            }
            for w in a..b {
                if w >= 2 * a && w < 2 * b {
                    return Err(format!("group [{a}, {b}) writes unit {w} that it reads"));
                }
                if live[w] {
                    return Err(format!("group [{a}, {b}) writes unit {w} before table {} read it", w / 2));
                }
                if out[w].is_some() {
                    return Err(format!("group [{a}, {b}) writes unit {w} twice"));
                }
            }
            for k in a..b {
                if done[k] {
                    return Err(format!("table {k} folded twice"));
                }
                live[2 * k] = false;
                live[2 * k + 1] = false;
                out[k] = Some(k);
                done[k] = true;
            }
            launches += 1;
        }
        for k in 0..ntab {
            if !done[k] || out[k] != Some(k) {
                return Err(format!("table {k} is not at its target"));
            }
        }
        Ok(launches)
    }

    #[test]
    fn fold_waves_never_overwrite_unread_source() {
        let mut checked = 0usize;
        for ntab in 1..=4096usize {
            let plan = fold_waves(ntab);
            let n = replay(ntab, &plan).unwrap_or_else(|e| panic!("ntab {ntab}: {e}"));
            // 2 launches for table 0 and ceil(log2 ntab) groups.
            let want = 2 + (usize::BITS - (ntab - 1).leading_zeros()) as usize;
            assert_eq!(n, want, "ntab {ntab}: launch count");
            assert!(plan.iter().all(|&(a, b)| b <= 2 * a), "ntab {ntab}: group bound");
            checked += 1;
        }
        assert_eq!(checked, 4096);
        assert_eq!(fold_waves(10), vec![(1, 2), (2, 4), (4, 8), (8, 10)]);
        assert!(fold_waves(0).is_empty() && fold_waves(1).is_empty());
    }

    /// Controls: each wrong plan must fail the replay.
    #[test]
    fn fold_waves_controls_fail_the_replay() {
        // A group 1 table too wide writes a unit that it reads.
        let wide = |ntab: usize| {
            let mut v = Vec::new();
            let mut a = 1usize;
            while a < ntab {
                let b = (2 * a + 1).min(ntab);
                v.push((a, b));
                a = b;
            }
            v
        };
        let mut wide_fail = 0;
        for ntab in 3..=64usize {
            if replay(ntab, &wide(ntab)).is_err() {
                wide_fail += 1;
            }
        }
        assert_eq!(wide_fail, 62, "every plan with b = 2 a + 1 fails from 3 tables");
        // Reverse order: a group writes source that no launch has read.
        let mut rev = fold_waves(10);
        rev.reverse();
        assert!(replay(10, &rev).unwrap_err().contains("before table"));
        // All tables in 1 launch.
        assert!(replay(10, &[(1, 10)]).is_err());
        // A missing table, and a table folded twice.
        assert!(replay(10, &[(1, 2), (2, 4), (4, 8)]).unwrap_err().contains("not at its target"));
        assert!(replay(4, &[(1, 2), (2, 4), (3, 4)]).is_err());
        // The honest plan passes (the replay can pass).
        assert!(replay(10, &fold_waves(10)).is_ok());
    }

    /// Later folds: source and target are disjoint and inside the buffer, for
    /// every length that still fits a half.
    #[test]
    fn other_half_is_disjoint_from_the_tables() {
        let mut checked = 0usize;
        for ntab in 1..=17usize {
            for lg in 1..=8u32 {
                // First fold: `ntab` tables of `2 h1` entries fill the buffer.
                let h1 = 1usize << lg;
                let (mid, cap) = (ntab * h1, 2 * ntab * h1);
                let (mut off, mut len) = (0usize, h1);
                while len >= 2 {
                    let t = other_half(off, mid, ntab, len).expect("tables inside a half");
                    let (s0, s1) = (off, off + ntab * len);
                    let (t0, t1) = (t, t + ntab * (len / 2));
                    assert!(s1 <= cap && t1 <= cap, "inside the buffer");
                    assert!(t1 <= s0 || s1 <= t0, "source [{s0}, {s1}) and target [{t0}, {t1}) overlap");
                    assert_ne!(t, off);
                    off = t;
                    len /= 2;
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
        // Controls: no half yet, tables longer than a half, an offset that is no half.
        assert_eq!(other_half(0, 0, 3, 4), None);
        assert_eq!(other_half(0, 12, 3, 8), None);
        assert_eq!(other_half(5, 12, 3, 4), None);
        assert_eq!(other_half(0, 12, usize::MAX, 2), None);
        assert_eq!(other_half(0, 12, 3, 4), Some(12));
        assert_eq!(other_half(12, 12, 3, 2), Some(0));
    }
}

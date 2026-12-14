//! Deterministic PCS buffer work only. No transcript, entropy, openings, roots
//! or query scheduling enter this module. Parallel work is indexed by root;
//! every vector retains the original serial row-addition order.
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, lift};
use ark_ff::Zero;
use rayon::prelude::*;
use zkml_reduction::adamw_native_private_pcs::{Error, Functional};
use zkml_reduction::hash_pcs::hash_pair;

/// Read-only slices of the same live original allocation, not secret copies.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    message: &'a [B],
    padding: &'a [B],
    rows: usize,
    columns: usize,
    pad: usize,
}
impl<'a> Rows<'a> {
    pub(super) fn new(
        message: &'a [B],
        padding: &'a [B],
        rows: usize,
        columns: usize,
        pad: usize,
    ) -> Result<Self, Error> {
        if rows == 0
            || columns == 0
            || rows.checked_mul(columns) != Some(message.len())
            || rows.checked_mul(pad) != Some(padding.len())
            || columns.checked_add(pad).is_none()
        {
            return Err(Error::Shape);
        }
        Ok(Self {
            message,
            padding,
            rows,
            columns,
            pad,
        })
    }
    fn length(&self) -> usize {
        self.columns + self.pad
    }
}

pub(super) fn tree(leaves: Vec<[u8; 32]>) -> Vec<Vec<[u8; 32]>> {
    // Each completed vector is moved into its permanent level exactly once.
    let mut levels = vec![leaves];
    while levels.last().expect("one level").len() > 1 {
        let level = levels.last().expect("one level");
        // Preserve the previous indexed parallel collection and small-level
        // fallback; only the ownership of completed levels changes.
        let next = if level.len() >= 1024 {
            level
                .par_chunks_exact(2)
                .with_min_len(256)
                .map(|p| hash_pair(&p[0], &p[1]))
                .collect()
        } else {
            level
                .chunks_exact(2)
                .map(|p| hash_pair(&p[0], &p[1]))
                .collect()
        };
        levels.push(next);
    }
    levels
}

pub(super) fn path(levels: &[Vec<[u8; 32]>], mut index: usize) -> Vec<[u8; 32]> {
    levels[..levels.len() - 1]
        .iter()
        .map(|level| {
            let sibling = level[index ^ 1];
            index >>= 1;
            sibling
        })
        .collect()
}

fn combined_message(input: &Rows<'_>, weights: &[E]) -> Vec<E> {
    let mut out = vec![E::zero(); input.length()];
    for row in 0..input.rows {
        for col in 0..input.columns {
            out[col] += weights[row] * lift(input.message[row * input.columns + col]);
        }
        for col in 0..input.pad {
            out[input.columns + col] += weights[row] * lift(input.padding[row * input.pad + col]);
        }
    }
    out
}

#[cfg(test)]
std::thread_local! {
    static BATCHES: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}
#[cfg(test)]
pub(super) fn reset_batch_counts() {
    BATCHES.with(|c| c.set((0, 0)));
}
#[cfg(test)]
pub(super) fn batch_counts() -> (usize, usize) {
    BATCHES.with(std::cell::Cell::get)
}
fn parallel_batch(count: usize) -> bool {
    let parallel = count > 1 && rayon::current_num_threads() > 1;
    #[cfg(test)]
    BATCHES.with(|c| {
        let (p, s) = c.get();
        c.set(if parallel { (p + 1, s) } else { (p, s + 1) });
    });
    parallel
}

pub(super) fn combined_messages(
    inputs: &[Rows<'_>],
    forms: &[Functional],
) -> Result<Vec<Vec<E>>, Error> {
    if inputs.len() != forms.len() || inputs.iter().zip(forms).any(|(r, f)| f.row.len() != r.rows) {
        return Err(Error::Shape);
    }
    Ok(if parallel_batch(inputs.len()) {
        inputs
            .par_iter()
            .zip(forms.par_iter())
            .map(|(input, form)| combined_message(input, &form.row))
            .collect()
    } else {
        inputs
            .iter()
            .zip(forms)
            .map(|(input, form)| combined_message(input, &form.row))
            .collect()
    })
}

fn code_test_owned(input: &Rows<'_>, weights: &[E], mask: &[E], mut blinder: Vec<E>) -> Vec<E> {
    for j in 0..blinder.len() {
        blinder[j] += weights[input.rows] * mask[j];
    }
    for row in 0..input.rows {
        for j in 0..input.columns {
            blinder[j] += weights[row] * lift(input.message[row * input.columns + j]);
        }
        for j in 0..input.pad {
            blinder[input.columns + j] += weights[row] * lift(input.padding[row * input.pad + j]);
        }
    }
    blinder
}

pub(super) fn code_tests(
    inputs: &[Rows<'_>],
    mixing: &[Vec<E>],
    masks: &[Vec<E>],
    blinders: Vec<Vec<E>>,
) -> Result<Vec<Vec<E>>, Error> {
    if inputs.len() != mixing.len()
        || inputs.len() != masks.len()
        || inputs.len() != blinders.len()
        || inputs
            .iter()
            .zip(mixing)
            .any(|(r, w)| w.len() != r.rows + 1)
        || inputs.iter().zip(masks).any(|(r, m)| m.len() != r.length())
        || inputs
            .iter()
            .zip(&blinders)
            .any(|(r, b)| b.len() != r.length())
    {
        return Err(Error::Shape);
    }
    // At this point the caller has encoded and bound the independent blinders'
    // codeword roots. Their original coefficient vectors can be consumed.
    Ok(if parallel_batch(inputs.len()) {
        blinders
            .into_par_iter()
            .enumerate()
            .map(|(i, b)| code_test_owned(&inputs[i], &mixing[i], &masks[i], b))
            .collect()
    } else {
        blinders
            .into_iter()
            .enumerate()
            .map(|(i, b)| code_test_owned(&inputs[i], &mixing[i], &masks[i], b))
            .collect()
    })
}

#[cfg(test)]
#[path = "buffer_tests.rs"]
mod tests;

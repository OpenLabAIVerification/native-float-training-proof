//! `zkml_cast_census <file.zkp>` — issue #99 D4: what a `.zkp` publishes OUTSIDE
//! the PCS at the committed cast sites. Streams the file
//! (`proof_wire::open_proof_file`, one layer resident at a time) and prints, per
//! layer, every committed cast site with a non-empty exception list
//! (`proof_wire::cast_exception_census`), the layer totals, and the sibling
//! disclosure `mlp.h`'s committed arm carries by design (`HCommittedProof::
//! exhibit`, one `(index, sign, magnitude)` per operand block). Diagnostic only:
//! it verifies nothing.
use zkml_reduction::proof_wire::{cast_exception_census, open_proof_file};

fn main() {
    let path = std::env::args().nth(1).expect("usage: zkml_cast_census <file.zkp>");
    let (_st, sp) = open_proof_file(&path).expect("open the .zkp");
    let (mut sites, mut exc, mut bytes, mut elems, mut exhibits) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut rsites, mut rtop, mut relems) = (0usize, 0usize, 0usize);
    println!(
        "layer | committed cast sites | exceptions | bytes | revealed elems (w,a,q each) | \
         mlp.h exhibits | REVEAL-arm sites | their elems | at fp8/bf16 top (bound on exceptions)"
    );
    for li in 0..sp.len() {
        let l = sp.layer(li).unwrap_or_else(|| panic!("layer {li} does not decode"));
        let all = cast_exception_census(&l);
        let (rows, reveal): (Vec<_>, Vec<_>) = all.into_iter().partition(|s| s.revealed_elems == 0);
        let (rt, re) = reveal.iter().fold((0, 0), |a, s| (a.0 + s.revealed_top, a.1 + s.revealed_elems));
        let (e, b, r): (usize, usize, usize) = rows.iter().fold((0, 0, 0), |a, s| {
            (a.0 + s.exceptions, a.1 + s.bytes, a.2 + s.revealed_rows * s.row_len)
        });
        let ex = l.mlp.mlp.h_committed.as_ref().map_or(0, |h| h.exhibit.len());
        println!("{li} | {} | {e} | {b} | {r} | {ex} | {} | {re} | {rt}", rows.len(), reveal.len());
        for s in &rows {
            println!(
                "    committed {} exceptions {} bytes {} rows {} x {}",
                s.site, s.exceptions, s.bytes, s.revealed_rows, s.row_len
            );
        }
        for s in reveal.iter().filter(|s| s.revealed_top > 0) {
            println!("    reveal {} top {} of {}", s.site, s.revealed_top, s.revealed_elems);
        }
        rsites += reveal.len();
        rtop += rt;
        relems += re;
        sites += rows.len();
        exc += e;
        bytes += b;
        elems += r;
        exhibits += ex;
    }
    println!(
        "TOTAL layers {} committed_cast_sites {sites} exceptions {exc} exception_bytes {bytes} \
         revealed_elems_per_column {elems} mlp_h_exhibits {exhibits} reveal_sites {rsites} \
         reveal_elems {relems} reveal_at_top {rtop}",
        sp.len()
    );
}

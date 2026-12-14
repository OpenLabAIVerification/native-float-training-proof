//! Typed producer clauses for the public-state constants and raw Threefry rule.
//! Required public/RNG statements are independently rebuilt before any ledger edge is admitted.
//! Storage membership and given outgoing private values are NOT producers.
use super::*;
#[derive(Default)]
pub(super) struct Producers {
    public: Vec<usize>,
    rng_inputs: [usize; 2],
    rng_outputs: Vec<usize>,
}
fn trace_cells(s: &Statement, record: &Value) -> Result<Vec<usize>, String> {
    let mut pages = BTreeMap::new();
    for p in record["trace_commitment"]["pages"]
        .as_array()
        .ok_or("state producer page inventory")?
    {
        pages.insert(
            binding::parse_root(&p["native"])?.commitment.root,
            (
                binding::number(&p["offset"])?,
                binding::number(&p["count"])?,
            ),
        );
    }
    let mut out = BTreeSet::new();
    for a in &s.anchors {
        let o = s.originals.get(a.origin).ok_or("state producer original")?;
        if let Some(&(offset, count)) = pages.get(&o.root.commitment.root) {
            if a.index < 24 || a.index >= 24 + count {
                return Err("state producer data selector".into());
            }
            out.insert(offset + a.index - 24);
        }
    }
    Ok(out.into_iter().collect())
}
fn approved_clause(
    state: &RegisteredStateBindings,
    components: &[(String, Statement)],
    id: &str,
) -> Result<Statement, String> {
    let found = components
        .iter()
        .filter(|(v, _)| v == id)
        .collect::<Vec<_>>();
    if found.len() != 1 {
        return Err("state producer exact required clause".into());
    }
    let actual = &found[0].1;
    // Rebuild these small typed clauses rather than treating a metadata label
    // or arbitrary caller-supplied RawMachine as computational authority.
    let approved = state.statement(
        id,
        actual
            .streaming
            .clone()
            .ok_or("state producer streaming clause")?,
    )?;
    if binding::canonical(&actual.public_json()?)? != binding::canonical(&approved.public_json()?)?
    {
        return Err("state producer differs from approved typed clause".into());
    }
    Ok(approved)
}
impl Producers {
    pub(super) fn from_approved(
        state: &RegisteredStateBindings,
        components: &[(String, Statement)],
        step: usize,
    ) -> Result<Self, String> {
        if !(1..=2).contains(&step) {
            return Err("state producer step".into());
        }
        let public = approved_clause(state, components, &format!("state.public.step{step}"))?;
        let rng = approved_clause(state, components, &format!("state.rng.step{step}"))?;
        let record = &state.records()[step - 1];
        let public = trace_cells(&public, record)?;
        let rng_outputs = trace_cells(&rng, record)?;
        let input = state.layout()["entries"]
            .as_array()
            .ok_or("state producer layout")?
            .iter()
            .find(|e| e["semantic_id"] == "root/input0019")
            .ok_or("state producer incoming RNG cell")?;
        if input["dtype"] != "u32"
            || input["count"] != 2
            || public.len() != 31
            || rng_outputs.len() != 16
        {
            return Err("state producer fixed public/RNG census".into());
        }
        let offset = binding::number(&input["offset"])?;
        Ok(Self {
            public,
            rng_inputs: [offset, offset + 1],
            rng_outputs,
        })
    }
    /// Public clauses prove fixed constants. The RNG clause is an actual
    /// partitionable20-round Threefry computation and becomes a producer ONLY
    /// when BOTH independently bound incoming key words are already computable.
    pub(super) fn apply(&self, known: &mut [bool]) -> Result<(usize, usize), String> {
        if self
            .public
            .iter()
            .chain(&self.rng_inputs)
            .chain(&self.rng_outputs)
            .any(|&i| i >= known.len())
        {
            return Err("state producer logical range".into());
        }
        let mut public = 0;
        for &i in &self.public {
            if !known[i] {
                public += 1;
                known[i] = true;
            }
        }
        let mut rng = 0;
        if self.rng_inputs.iter().all(|&i| known[i]) {
            for &i in &self.rng_outputs {
                if !known[i] {
                    rng += 1;
                    known[i] = true;
                }
            }
        }
        Ok((public, rng))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_constants_do_not_bootstrap_unknown_rng() {
        let p = Producers {
            public: vec![1],
            rng_inputs: [2, 3],
            rng_outputs: vec![4, 5],
        };
        let mut known = vec![false; 6];
        assert_eq!(p.apply(&mut known).unwrap(), (1, 0));
        assert!(known[1]);
        assert!(!known[4]);
        known[2] = true;
        assert_eq!(p.apply(&mut known).unwrap(), (0, 0));
        known[3] = true;
        assert_eq!(p.apply(&mut known).unwrap(), (0, 2));
        assert_eq!(p.apply(&mut known).unwrap(), (0, 0));
    }
    #[test]
    fn bad_state_selector_refuses_before_mutating_known() {
        let p = Producers {
            public: vec![1],
            rng_inputs: [2, 3],
            rng_outputs: vec![99],
        };
        let mut known = vec![false; 6];
        assert!(p.apply(&mut known).is_err());
        assert!(known.iter().all(|&v| !v));
    }
}

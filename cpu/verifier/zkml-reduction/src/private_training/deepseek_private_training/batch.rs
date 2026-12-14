//! Private batch -> native input/rolled-label bridge. The masked terminal
//! protocol label is zero while native roll returns the first token there.
//! Both rules and the zero mask are constrained explicitly.
use super::*;
use crate::{
    goldilocks::Goldilocks as B,
    private_training::{
        arithmetic::{Circuit, Wire},
        deepseek_trace_binding::{
            coordinator::machine::ApprovedMachine,
            planner::{Part, Plan},
        },
        tiny_transformer_layout::Shape,
    },
};
use ark_ff::{One, Zero};
use std::sync::Arc;

const INPUTS: usize = 27;
const OUTPUTS: usize = 24;
const NODES: usize = INPUTS + OUTPUTS;
#[derive(Clone)]
pub struct BatchMachine {
    step: usize,
}
fn bounded(c: &mut Circuit, value: u32, width: usize) -> Wire {
    let word = c.alloc(B::from(value));
    let mut terms = vec![(word, -B::one())];
    for i in 0..width {
        let b = c.alloc(B::from((value >> i) & 1));
        c.assert_product(
            vec![(b, B::one())],
            vec![(b, B::one()), (0, -B::one())],
            vec![],
        );
        terms.push((b, B::from(1u64 << i)));
    }
    c.assert_zero(terms);
    word
}
fn constant(c: &mut Circuit, w: Wire, v: u32) {
    c.assert_zero(vec![(w, B::one()), (0, -B::from(v))]);
}
impl BatchMachine {
    pub fn new(step: usize) -> Result<Self, String> {
        if !(1..=2).contains(&step) {
            return Err("private batch step".into());
        }
        Ok(Self { step })
    }
}
impl ApprovedMachine for BatchMachine {
    fn identity(&self) -> Result<Value, String> {
        Ok(
            json!({"schema":"tiny792-private-batch-native-bridge-v1","step":self.step,"policy":"batch27-index-offset-sequence8-tokens8-labels8-mask8;raw3bit-IDs;first7labels-shift;private-terminal-zero;native-terminal-first-token;mask-first7-one-last-zero;mask-f32-encoding-not-numeric-cast"}),
        )
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        let mut x = vec![0; INPUTS];
        x[0] = (self.step - 1) as u32;
        x[1] = if self.step == 1 { 0 } else { 8 };
        x[2] = 8;
        x[19..26].fill(1);
        Ok(x)
    }
    fn evaluate(&self, x: &[u32]) -> Result<Vec<u32>, String> {
        if x.len() != INPUTS {
            return Err("private batch raw input census".into());
        }
        let mut out = x.to_vec();
        out.extend_from_slice(&x[3..11]);
        out.extend(x[19..27].iter().map(|&b| b.wrapping_mul(0x3f800000)));
        out.extend((0..8).map(|i| x[3 + (i + 1) % 8]));
        Ok(out)
    }
    fn plan(&self) -> Result<Plan, String> {
        let x = self.public_control_inputs()?;
        let cells = self.evaluate(&x)?;
        let (c, _) = self.compile_packet(0, &cells)?;
        let p = Plan {
            graph_sha256: binding::sha(&binding::canonical(&self.identity()?)?),
            policy_sha256: binding::sha(POLICY),
            inputs: INPUTS,
            nodes: NODES,
            outputs: (INPUTS..NODES).collect(),
            parts: vec![Part {
                first: INPUTS,
                end: NODES,
                sources: (0..INPUTS).collect(),
                ports: (0..NODES).collect(),
                estimated: Shape::of(&c.program),
            }],
        };
        p.coverage()?;
        Ok(p)
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if part != 0 || cells.len() != NODES {
            return Err("private batch packet geometry".into());
        }
        let mut c = Circuit::new();
        let mut ports = Vec::new();
        for (i, &value) in cells.iter().enumerate() {
            let width = if i >= INPUTS {
                32
            } else {
                match i {
                    0 => 1,
                    1 => 13,
                    2 => 4,
                    3..=18 => 3,
                    _ => 1,
                }
            };
            ports.push(bounded(&mut c, value, width));
        }
        constant(&mut c, ports[0], (self.step - 1) as u32);
        constant(&mut c, ports[2], 8);
        let delta = bounded(&mut c, 6144u32.wrapping_sub(cells[1]), 13);
        c.assert_zero(vec![
            (ports[1], B::one()),
            (delta, B::one()),
            (0, -B::from(6144u32)),
        ]);
        for i in 0..8 {
            if i < 7 {
                c.assert_zero(vec![(ports[11 + i], B::one()), (ports[4 + i], -B::one())]);
                constant(&mut c, ports[19 + i], 1);
            } else {
                constant(&mut c, ports[18], 0);
                constant(&mut c, ports[26], 0);
            }
            c.assert_zero(vec![
                (ports[INPUTS + i], B::one()),
                (ports[3 + i], -B::one()),
            ]);
            c.assert_zero(vec![
                (ports[INPUTS + 8 + i], B::one()),
                (ports[19 + i], -B::from(0x3f800000u32)),
            ]);
            c.assert_zero(vec![
                (ports[INPUTS + 16 + i], B::one()),
                (ports[3 + (i + 1) % 8], -B::one()),
            ]);
        }
        Ok((c, ports))
    }
}

pub fn statement(
    run: &AcceptedRun,
    step: usize,
    limits: streaming::Limits,
) -> Result<Statement, String> {
    let machine = Arc::new(BatchMachine::new(step)?);
    let mut originals = vec![origin(&run.batches()[step - 1])];
    originals.extend(run.traces()[step - 1].iter().map(origin));
    let mut anchors = (0..INPUTS)
        .map(|node| Anchor {
            id: format!("batch/{node}"),
            node,
            origin: 0,
            index: 24 + node,
        })
        .collect::<Vec<_>>();
    let (es, _) = binding::entries(run.trace_layout())?;
    let byid = run.trace_layout()["entries"]
        .as_array()
        .ok_or("private batch trace layout")?
        .iter()
        .zip(es)
        .map(|(v, e)| {
            Ok((
                v["semantic_id"]
                    .as_str()
                    .ok_or("private batch semantic ID")?
                    .to_owned(),
                e,
            ))
        })
        .collect::<Result<BTreeMap<_, _>, String>>()?;
    for (block, sid, dtype) in [
        (0, "root/input0017", "i32"),
        (1, "root/input0018", "f32"),
        (2, "root/e0096:jit/out0", "i32"),
    ] {
        let e = byid.get(sid).ok_or("private batch trace source")?;
        if e.dtype != dtype || e.count != 8 {
            return Err("private batch trace type/census".into());
        }
        for i in 0..8 {
            let logical = e.offset + i;
            anchors.push(Anchor {
                id: format!("native-batch/{sid}/{i}"),
                node: INPUTS + 8 * block + i,
                origin: 1 + logical / binding::PAGE_DATA,
                index: 24 + logical % binding::PAGE_DATA,
            });
            // Bind the raw incoming token to the same native original cell,
            // in addition to its constrained copy output. This makes every
            // original-source obligation a literal same-node root equality.
            if block == 0 {
                anchors.push(Anchor {
                    id: format!("native-original-token/{i}"),
                    node: 3 + i,
                    origin: 1 + logical / binding::PAGE_DATA,
                    index: 24 + logical % binding::PAGE_DATA,
                });
            }
        }
    }
    Statement::new_machine_streaming(
        machine,
        originals,
        anchors,
        component_context(run, &format!("private-batch.step{step}")),
        limits,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn private_last_zero_and_native_last_first_are_both_constrained() {
        let m = BatchMachine::new(2).unwrap();
        let mut x = m.public_control_inputs().unwrap();
        x[3..11].copy_from_slice(&[7, 1, 2, 3, 4, 5, 6, 0]);
        x[11..18].copy_from_slice(&[1, 2, 3, 4, 5, 6, 0]);
        let cells = m.evaluate(&x).unwrap();
        let (c, _) = m.compile_packet(0, &cells).unwrap();
        c.check().unwrap();
        assert_eq!(cells[18], 0);
        assert_eq!(cells[NODES - 1], 7);
        assert_eq!(cells[INPUTS + 15], 0);
        let mut bad = cells.clone();
        bad[NODES - 1] = 0;
        assert!(m.compile_packet(0, &bad).unwrap().0.check().is_err());
        let mut bad = x.clone();
        bad[18] = 7;
        assert!(
            m.compile_packet(0, &m.evaluate(&bad).unwrap())
                .unwrap()
                .0
                .check()
                .is_err()
        );
    }
    #[test]
    fn private_batch_program_independent_and_domain_failures_reject() {
        for step in 1..=2 {
            let m = BatchMachine::new(step).unwrap();
            let zero = m.public_control_inputs().unwrap();
            let mut x = zero.clone();
            x[3..11].copy_from_slice(&[7, 6, 5, 4, 3, 2, 1, 0]);
            x[11..18].copy_from_slice(&[6, 5, 4, 3, 2, 1, 0]);
            let a = m.compile_packet(0, &m.evaluate(&zero).unwrap()).unwrap().0;
            let b = m.compile_packet(0, &m.evaluate(&x).unwrap()).unwrap().0;
            a.check().unwrap();
            b.check().unwrap();
            assert_eq!(a.program, b.program);
            for (i, value) in [(3, 8), (19, 0), (26, 1), (0, 2), (1, 6145)] {
                let mut bad = x.clone();
                bad[i] = value;
                assert!(
                    m.compile_packet(0, &m.evaluate(&bad).unwrap())
                        .unwrap()
                        .0
                        .check()
                        .is_err()
                );
            }
        }
    }
}

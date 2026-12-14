//! Verifier-owned raw state recipes for the common authenticated packet stream.
use super::*;
use crate::private_training::{
    deepseek_trace_binding::{
        canonical,
        coordinator::machine::ApprovedMachine,
        planner::{Part, Plan},
        sha,
    },
    tiny_transformer_layout::Shape,
};
use serde_json::{Value, json};

fn plan(
    identity: &Value,
    inputs: usize,
    outputs: Vec<usize>,
    packets: Vec<(Vec<usize>, usize, Shape)>,
) -> Result<Plan, String> {
    let mut first = inputs;
    let parts = packets
        .into_iter()
        .map(|(sources, count, estimated)| {
            let end = first + count;
            let part = Part {
                first,
                end,
                ports: sources.iter().copied().chain(first..end).collect(),
                sources,
                estimated,
            };
            first = end;
            part
        })
        .collect();
    let result = Plan {
        graph_sha256: sha(&canonical(identity)?),
        policy_sha256: sha(POLICY),
        inputs,
        nodes: first,
        outputs,
        parts,
    };
    result.coverage()?;
    Ok(result)
}

#[derive(Clone)]
pub struct RngSplit;
impl ApprovedMachine for RngSplit {
    fn identity(&self) -> Result<Value, String> {
        Ok(
            json!({"schema":"deepseek-approved-raw-rng-machine-v1","policy":sha(POLICY),"inputs":2,"outputs":4}),
        )
    }
    fn plan(&self) -> Result<Plan, String> {
        let sample = compile_rng_split([0, 0]);
        plan(
            &self.identity()?,
            2,
            (2..6).collect(),
            vec![(vec![0, 1], 4, Shape::of(&sample.circuit.program))],
        )
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        Ok(vec![0, 0])
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        let key: [u32; 2] = input.try_into().map_err(|_| "raw RNG input shape")?;
        Ok(input
            .iter()
            .copied()
            .chain(split(key).into_iter().flatten())
            .collect())
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if part != 0 || cells.len() != 6 {
            return Err("raw RNG packet shape".into());
        }
        let c = compile_rng_split([cells[0], cells[1]]);
        let ports = c.ports();
        Ok((c.circuit, ports))
    }
}

/// Each source storage word is itself an authenticated output. The extra ONE
/// per packet ensures a nonempty computed range without duplicating all words.
#[derive(Clone)]
pub struct StorageGuards {
    types: Vec<Storage>,
}
impl StorageGuards {
    pub const CHUNK: usize = 512;
    pub fn new(types: Vec<Storage>) -> Result<Self, String> {
        if types.is_empty() || types.len() > 1 << 20 {
            return Err("raw storage source cap".into());
        }
        Ok(Self { types })
    }
    fn packet_count(&self) -> usize {
        self.types.len().div_ceil(Self::CHUNK)
    }
}
impl ApprovedMachine for StorageGuards {
    fn identity(&self) -> Result<Value, String> {
        Ok(
            json!({"schema":"deepseek-approved-storage-machine-v1","policy":sha(POLICY),"chunk":Self::CHUNK,
            "types":self.types.iter().map(|t|match t{Storage::Raw32=>"u32",Storage::Byte=>"u8",Storage::Boolean=>"bool",Storage::Bf16Expanded=>"bf16-expanded"}).collect::<Vec<_>>()}),
        )
    }
    fn plan(&self) -> Result<Plan, String> {
        let packets = self
            .types
            .chunks(Self::CHUNK)
            .enumerate()
            .map(|(i, types)| {
                let start = i * Self::CHUNK;
                let c =
                    compile_storage_guards(&vec![0; types.len()], types).map_err(str::to_owned)?;
                Ok((
                    (start..start + types.len()).collect(),
                    1,
                    Shape::of(&c.circuit.program),
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        plan(
            &self.identity()?,
            self.types.len(),
            (0..self.types.len()).collect(),
            packets,
        )
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        Ok(vec![0; self.types.len()])
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        if input.len() != self.types.len() {
            return Err("raw storage input shape".into());
        }
        Ok(input
            .iter()
            .copied()
            .chain(std::iter::repeat_n(1, self.packet_count()))
            .collect())
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if part >= self.packet_count() || cells.len() != self.types.len() + self.packet_count() {
            return Err("raw storage packet shape".into());
        }
        let start = part * Self::CHUNK;
        let end = (start + Self::CHUNK).min(self.types.len());
        let mut c = compile_storage_guards(&cells[start..end], &self.types[start..end])
            .map_err(str::to_owned)?;
        c.inputs.push(0);
        Ok((c.circuit, c.inputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn machine_plans_and_programs_do_not_depend_on_private_state() {
        for input in [[0, 0], [u32::MAX, 0x7fc00001]] {
            let p = RngSplit.plan().unwrap();
            p.coverage().unwrap();
            let values = RngSplit.evaluate(&input).unwrap();
            let (c, wires) = RngSplit.compile_packet(0, &values).unwrap();
            c.check().unwrap();
            assert_eq!(wires.len(), 6);
            assert!(p.parts[0].estimated.bounds(Shape::of(&c.program)));
            assert_eq!(
                c.program,
                RngSplit
                    .compile_packet(0, &RngSplit.evaluate(&[0, 0]).unwrap())
                    .unwrap()
                    .0
                    .program
            );
        }
    }
    #[test]
    fn storage_machine_chunks_without_float_decoding_or_duplicate_outputs() {
        let m = StorageGuards::new(vec![Storage::Raw32; 513]).unwrap();
        let p = m.plan().unwrap();
        assert_eq!(p.nodes, 515);
        assert_eq!(p.parts.len(), 2);
        assert_eq!(p.outputs, (0..513).collect::<Vec<_>>());
        let values = m.evaluate(&vec![0xffff_ffff; 513]).unwrap();
        for i in 0..2 {
            let (c, ports) = m.compile_packet(i, &values).unwrap();
            c.check().unwrap();
            assert_eq!(ports.len(), p.parts[i].ports.len());
        }
        let bytes = StorageGuards::new(vec![Storage::Byte]).unwrap();
        let values = bytes.evaluate(&[256]).unwrap();
        assert!(bytes.compile_packet(0, &values).unwrap().0.check().is_err());
    }
}

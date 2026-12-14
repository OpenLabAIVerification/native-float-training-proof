//! Canonical staged decomposition of every online E4 forward/dX/dW operation.
//! No monolithic projection Program is constructed. These are approved recipe
//! packets and numeric evaluation, not a complete registered proof producer.
use super::{canonical, planner::Plan, sha};
use crate::private_training::{
    deepseek_exact_fp8 as exact,
    fp32_graph::{Graph, Op},
};
use serde_json::json;
pub const POLICY:&[u8]=b"deepseek-s8-projection-packets-v1;M8-seven-approved-projections;raw-X-masterW-D;BF16-RNE-then-resultFTZ;current-online-amax;E4M3FN;exact-dot-RNE32;two-separate-scale-muls-plus-positivezero;fwd-dX-BF16;dW-FP32;forward-cached-X-dequant-transpose-requant;every-graph-node-port;every-stage-edge-authenticated-before-complete-acceptance\0";
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Relation {
    Graph { graph: Graph, plan: Plan },
    Dot { contraction: usize },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage {
    pub label: String,
    pub inputs: Vec<usize>,
    pub node_cells: Vec<usize>,
    pub outputs: Vec<usize>,
    pub relation: Relation,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionPlan {
    pub projection: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub source_words: usize,
    pub cells: usize,
    pub stages: Vec<Stage>,
    pub outputs: Vec<usize>,
}
struct Builder {
    cells: usize,
    stages: Vec<Stage>,
}
impl Builder {
    fn graph(&mut self, label: String, g: Graph, input: Vec<usize>) -> Result<Vec<usize>, String> {
        if input.len() != g.input_len || input.iter().any(|&x| x >= self.cells) {
            return Err("stage graph sources".into());
        }
        let plan = Plan::from_approved_graph(&g)?;
        let mut cells = input.clone();
        for _ in g.input_len..g.nodes.len() {
            cells.push(self.cells);
            self.cells += 1;
        }
        let outputs = g.outputs.iter().map(|&i| cells[i]).collect::<Vec<_>>();
        self.stages.push(Stage {
            label,
            inputs: input,
            node_cells: cells,
            outputs: outputs.clone(),
            relation: Relation::Graph { graph: g, plan },
        });
        Ok(outputs)
    }
    fn dot(&mut self, label: String, a: &[usize], b: &[usize]) -> Result<usize, String> {
        if a.len() != b.len() || !(1..=128).contains(&a.len()) {
            return Err("dot stage shape".into());
        }
        let y = self.cells;
        self.cells += 1;
        self.stages.push(Stage {
            label,
            inputs: a.iter().chain(b).copied().collect(),
            node_cells: vec![y],
            outputs: vec![y],
            relation: Relation::Dot {
                contraction: a.len(),
            },
        });
        Ok(y)
    }
    fn quant(&mut self, label: String, input: Vec<usize>) -> Result<(usize, Vec<usize>), String> {
        let o = self.graph(
            label,
            exact::quantization_graph(input.len()).map_err(|_| "quant graph")?,
            input,
        )?;
        Ok((o[0], o[1..].to_vec()))
    }
    fn row_quant(
        &mut self,
        label: &str,
        input: &[usize],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<usize>, Vec<Vec<usize>>), String> {
        if input.len() != rows * cols {
            return Err("row quant shape".into());
        }
        let mut scales = Vec::new();
        let mut values = Vec::new();
        for (i, row) in input.chunks_exact(cols).enumerate() {
            let (s, q) = self.quant(format!("{label}.{i}"), row.to_vec())?;
            scales.push(s);
            values.push(q);
        }
        Ok((scales, values))
    }
    fn matrix(
        &mut self,
        label: &str,
        a: &[Vec<usize>],
        sa: &[usize],
        b: &[Vec<usize>],
        sb: &[usize],
        bf16: bool,
    ) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        for (i, row) in a.iter().enumerate() {
            for (j, other) in b.iter().enumerate() {
                let dot = self.dot(format!("{label}.dot.{i}.{j}"), row, other)?;
                let mut g = Graph::new(3);
                let zero = g.constant(0);
                let p = g.operation(Op::Mul, 0, Some(1), None);
                let p = g.flush(p);
                let p = g.operation(Op::Mul, p, Some(2), None);
                let p = g.flush(p);
                let p = g.operation(Op::Add, zero, Some(p), None);
                let mut p = g.flush(p);
                if bf16 {
                    p = g.bf16_cast(p);
                    p = g.flush(p);
                }
                g.outputs = vec![p];
                out.extend(self.graph(
                    format!("{label}.epilogue.{i}.{j}"),
                    g,
                    vec![dot, sa[i], sb[j]],
                )?);
            }
        }
        Ok(out)
    }
}
fn transpose(v: &[usize], r: usize, c: usize) -> Vec<usize> {
    (0..c)
        .flat_map(|j| (0..r).map(move |i| v[i * c + j]))
        .collect()
}
impl ProjectionPlan {
    /// Explicit synthetic Graph+exact-dot recipe for a SMALL genuine streaming
    /// test. It is not an eighth S8 model projection or a complete VJP.
    pub fn toy_hybrid() -> Result<Self, String> {
        let mut b = Builder {
            cells: 2,
            stages: Vec::new(),
        };
        let mut g = Graph::new(1);
        let v = g.bf16_cast(0);
        let v = g.flush(v);
        g.outputs = vec![v];
        let cast = b.graph("toy.used-master-bf16".into(), g, vec![0])?[0];
        let y = b.dot("toy.exact-E4-dot".into(), &[cast], &[1])?;
        let p = Self {
            projection: usize::MAX,
            m: 1,
            n: 1,
            k: 1,
            source_words: 2,
            cells: b.cells,
            stages: b.stages,
            outputs: vec![y],
        };
        p.coverage()?;
        Ok(p)
    }
    pub fn for_projection(projection: usize) -> Result<Self, String> {
        let (m, n, k) = match projection {
            0..=3 => (8, 8, 8),
            4 | 5 => (8, 16, 8),
            6 => (8, 8, 16),
            _ => return Err("approved projection".into()),
        };
        let source_words = m * k + n * k + m * n;
        let mut b = Builder {
            cells: source_words,
            stages: Vec::new(),
        };
        let mut g = Graph::new(source_words);
        g.outputs = (0..source_words)
            .map(|i| {
                let x = g.bf16_cast(i);
                g.flush(x)
            })
            .collect();
        let views = b.graph("source-bf16-views".into(), g, (0..source_words).collect())?;
        let x = &views[..m * k];
        let w = &views[m * k..m * k + n * k];
        let d = &views[m * k + n * k..];
        let (sx, qx) = b.row_quant("forward.X", x, m, k)?;
        let (sw, qw) = b.quant("forward.weight-block".into(), w.to_vec())?;
        let wr = qw.chunks_exact(k).map(|r| r.to_vec()).collect::<Vec<_>>();
        let y = b.matrix("forward", &qx, &sx, &wr, &vec![sw; n], true)?;
        let (sd, qd) = b.row_quant("dX.D", d, m, n)?;
        let wt = transpose(&qw, n, k);
        let wtr = wt.chunks_exact(n).map(|r| r.to_vec()).collect::<Vec<_>>();
        let dx = b.matrix("dX", &qd, &sd, &wtr, &vec![sw; k], true)?;
        let mut cached = Vec::new();
        for (i, row) in qx.iter().enumerate() {
            let mut g = Graph::new(k + 1);
            g.outputs = (0..k)
                .map(|j| {
                    let p = g.operation(Op::Mul, j, Some(k), None);
                    g.flush(p)
                })
                .collect();
            let mut input = row.clone();
            input.push(sx[i]);
            cached.extend(b.graph(format!("dW.cached-X-dequant.{i}"), g, input)?);
        }
        let dt = transpose(d, m, n);
        let xt = transpose(&cached, m, k);
        let (sdt, qdt) = b.row_quant("dW.D-transpose", &dt, n, m)?;
        let (sxt, qxt) = b.row_quant("dW.cached-X-transpose", &xt, k, m)?;
        let dw = b.matrix("dW", &qdt, &sdt, &qxt, &sxt, false)?;
        let outputs = y.into_iter().chain(dx).chain(dw).collect();
        let p = Self {
            projection,
            m,
            n,
            k,
            source_words,
            cells: b.cells,
            stages: b.stages,
            outputs,
        };
        p.coverage()?;
        Ok(p)
    }
    pub fn coverage(&self) -> Result<(), String> {
        let mut at = self.source_words;
        for s in &self.stages {
            if s.inputs.iter().any(|&i| i >= at) {
                return Err("stage source order".into());
            }
            match &s.relation {
                Relation::Graph { graph, plan } => {
                    plan.validate(graph)?;
                    if s.inputs.len() != graph.input_len
                        || s.node_cells.len() != graph.nodes.len()
                        || s.node_cells[..graph.input_len] != s.inputs
                    {
                        return Err("stage graph cell map".into());
                    }
                    for &i in &s.node_cells[graph.input_len..] {
                        if i != at {
                            return Err("stage node coverage".into());
                        }
                        at += 1;
                    }
                    if s.outputs
                        != graph
                            .outputs
                            .iter()
                            .map(|&i| s.node_cells[i])
                            .collect::<Vec<_>>()
                    {
                        return Err("stage graph outputs".into());
                    }
                }
                Relation::Dot { contraction } => {
                    if s.inputs.len() != 2 * contraction
                        || s.node_cells != vec![at]
                        || s.outputs != vec![at]
                    {
                        return Err("stage dot map".into());
                    }
                    at += 1;
                }
            }
        }
        if at != self.cells
            || self.outputs.len()
                != if self.projection == usize::MAX {
                    1
                } else {
                    self.m * self.n + self.m * self.k + self.n * self.k
                }
            || self.outputs.iter().any(|&i| i >= at)
        {
            return Err("projection output coverage".into());
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<(), String> {
        let canonical = if self.projection == usize::MAX {
            Self::toy_hybrid()?
        } else {
            Self::for_projection(self.projection)?
        };
        if self != &canonical {
            return Err("noncanonical projection packet recipe".into());
        }
        Ok(())
    }
    pub fn digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(sha(&canonical(
            &json!({"policy":sha(POLICY),"projection":self.projection,"cells":self.cells,"outputs":self.outputs,"stages":self.stages.iter().map(|s|json!({"label":s.label,"inputs":s.inputs,"node_cells":s.node_cells,"outputs":s.outputs,"relation":match &s.relation{Relation::Graph{plan,..}=>json!({"graph_plan":plan.digest().unwrap()}),Relation::Dot{contraction}=>json!({"exact_e4_dot":contraction,"policy":sha(exact::POLICY)})}})).collect::<Vec<_>>()}),
        )?))
    }
    pub fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        let cells = self.evaluate_cells(input)?;
        Ok(self.outputs.iter().map(|&i| cells[i]).collect())
    }
    pub fn evaluate_cells(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        self.validate()?;
        if input.len() != self.source_words {
            return Err("projection sources".into());
        }
        let mut cells = input.to_vec();
        for s in &self.stages {
            let v = s.inputs.iter().map(|&i| cells[i]).collect::<Vec<_>>();
            match &s.relation {
                Relation::Graph { graph, .. } => {
                    let nodes = graph.eval(&v).map_err(|_| "stage graph evaluation")?;
                    cells.extend_from_slice(&nodes[graph.input_len..]);
                }
                Relation::Dot { contraction: k } => {
                    let mut sum = 0i64;
                    for i in 0..*k {
                        let a = exact::integer_units(v[i]).map_err(|_| "dot E4 lhs")?;
                        let b = exact::integer_units(v[k + i]).map_err(|_| "dot E4 rhs")?;
                        sum = sum
                            .checked_add(a.checked_mul(b).ok_or("dot product overflow")?)
                            .ok_or("dot sum overflow")?;
                    }
                    cells.push(exact::round_units(sum).map_err(|_| "dot RNE")?);
                }
            }
        }
        if cells.len() != self.cells {
            return Err("stage cell census".into());
        }
        Ok(cells)
    }
    pub fn packet_count(&self) -> usize {
        self.stages
            .iter()
            .map(|s| match &s.relation {
                Relation::Graph { plan, .. } => plan.parts.len(),
                Relation::Dot { .. } => 1,
            })
            .sum()
    }
    /// One packet Program only; cell ports are the exact authenticated edge map.
    pub fn compile_packet(
        &self,
        stage: usize,
        part: usize,
        all_cells: &[u32],
    ) -> Result<
        (
            crate::private_training::arithmetic::Circuit,
            Vec<usize>,
            Vec<usize>,
        ),
        String,
    > {
        self.validate()?;
        if all_cells.len() != self.cells {
            return Err("complete private cell witness".into());
        }
        let s = self.stages.get(stage).ok_or("stage")?;
        match &s.relation {
            Relation::Graph { graph, plan } => {
                let values = s
                    .node_cells
                    .iter()
                    .map(|&i| all_cells[i])
                    .collect::<Vec<_>>();
                let c = plan.compile_part(graph, part, &values)?;
                let cellports = plan.parts[part]
                    .ports
                    .iter()
                    .map(|&i| s.node_cells[i])
                    .collect();
                let wires = c
                    .input_words
                    .iter()
                    .chain(&c.output_words)
                    .map(|w| w.raw)
                    .collect();
                Ok((c.circuit, wires, cellports))
            }
            Relation::Dot { contraction: k } => {
                if part != 0 {
                    return Err("dot part".into());
                }
                let v = s.inputs.iter().map(|&i| all_cells[i]).collect::<Vec<_>>();
                let c = exact::compile_dot(&v[..*k], &v[*k..]).map_err(|_| "dot packet compile")?;
                crate::private_training::argument::program_chunks(&c.circuit.program)
                    .map_err(|_| "dot packet caps")?;
                let ports = c.ports();
                Ok((
                    c.circuit,
                    ports,
                    s.inputs.iter().chain(&s.outputs).copied().collect(),
                ))
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_projection_stages_are_canonical_and_cover_all_cells() {
        for p in 0..7 {
            let plan = ProjectionPlan::for_projection(p).unwrap();
            plan.coverage().unwrap();
            assert!(plan.packet_count() > 1);
            assert_eq!(
                plan.outputs.len(),
                plan.m * plan.n + plan.m * plan.k + plan.n * plan.k
            );
            let mut bad = plan.clone();
            bad.stages[0].node_cells[0] += 1;
            assert!(bad.coverage().is_err());
        }
    }
    #[test]
    fn staged_full_s8_matches_existing_numerical_relation() {
        let p = ProjectionPlan::for_projection(0).unwrap();
        let x = vec![1f32.to_bits(); 64];
        let w = vec![2f32.to_bits(); 64];
        let d = vec![3f32.to_bits(); 64];
        let input = x.iter().chain(&w).chain(&d).copied().collect::<Vec<_>>();
        let actual = p.evaluate(&input).unwrap();
        let expected = exact::linear::bounded::s8::evaluate(
            exact::linear::bounded::s8::Shape { m: 8, n: 8, k: 8 },
            &x,
            &w,
            &d,
        )
        .unwrap();
        assert_eq!(actual, expected);
    }
}

//! Z-L6 parse map (test builds only): the parts of a proof file as the
//! verifier's own reader cut them, and the query indices the verifier
//! derived for each tree part. `experiments/tools/pg4_len.py` reads the JSON.
//!
//! A reader calls [`ParseMap::part`] after it consumes a part, with
//! `Reader::remaining()` before and after. Nothing here reads the file
//! length: the parts come from the reader's cursor.

/// A tree part: leaves of `leaf_bytes` at depth `depth`, indices `>> shift`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    pub depth: u32,
    pub shift: u32,
    pub leaf_bytes: u64,
    pub indices: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub tree: Option<Tree>,
}

#[derive(Clone, Debug)]
pub struct ParseMap {
    file: String,
    size: u64,
    parts: Vec<Part>,
}

impl ParseMap {
    /// `size` is the whole buffer the reader was built on.
    pub fn new(file: &str, size: usize) -> Self {
        ParseMap { file: file.to_string(), size: size as u64, parts: Vec::new() }
    }

    /// Record the part the reader consumed between `remaining_before` and
    /// `remaining_after`. Refuses a part that starts away from the end of
    /// the last one (a gap or an overlap).
    pub fn part(&mut self, name: &str, remaining_before: usize, remaining_after: usize, tree: Option<Tree>) -> Result<(), String> {
        if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b)) {
            return Err(format!("part name {name:?} not plain"));
        }
        if remaining_after > remaining_before || remaining_before as u64 > self.size {
            return Err(format!("part {name}: cursor moved backwards"));
        }
        let offset = self.size - remaining_before as u64;
        if offset != self.end() {
            return Err(format!("part {name}: starts at {offset}, last part ended at {}", self.end()));
        }
        self.parts.push(Part { name: name.to_string(), offset, length: (remaining_before - remaining_after) as u64, tree });
        Ok(())
    }

    fn end(&self) -> u64 {
        self.parts.last().map_or(0, |p| p.offset + p.length)
    }

    /// Every byte belongs to a part.
    pub fn finish(&self) -> Result<(), String> {
        if self.end() == self.size { Ok(()) } else { Err(format!("parts end at {}, file has {} bytes", self.end(), self.size)) }
    }

    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// The JSON of `pg4_len.py` (`size` is the reader's buffer length).
    pub fn to_json(&self) -> String {
        let mut s = format!("{{\"file\": \"{}\", \"size\": {}, \"parts\": [", self.file.replace('\\', "/").replace('"', ""), self.size);
        for (i, p) in self.parts.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("{{\"name\": \"{}\", \"offset\": {}, \"length\": {}", p.name, p.offset, p.length));
            if let Some(t) = &p.tree {
                let ix: Vec<String> = t.indices.iter().map(|x| x.to_string()).collect();
                s.push_str(&format!(
                    ", \"tree\": {{\"depth\": {}, \"shift\": {}, \"leaf_bytes\": {}, \"indices\": [{}]}}",
                    t.depth, t.shift, t.leaf_bytes, ix.join(", ")
                ));
            }
            s.push('}');
        }
        s.push_str("]}");
        s
    }

    /// Write the JSON to `path` (tests and the verifier binary under the
    /// test-only feature).
    pub fn write(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_verifier::wire::Reader;

    /// The L2 bytes of a tree part, independent of `pg4_len.py`: distinct
    /// leaves x `leaf_bytes` + 32 x siblings not held on the way up.
    fn l2(t: &Tree) -> u64 {
        let mut held: Vec<u64> = t.indices.iter().map(|q| q >> t.shift).collect();
        held.sort();
        held.dedup();
        let leaves = held.len() as u64;
        let mut sib = 0u64;
        for _ in 0..t.depth {
            let mut parents: Vec<u64> = held.iter().map(|x| x >> 1).collect();
            parents.dedup();
            for p in &parents {
                for c in [2 * p, 2 * p + 1] {
                    if !held.contains(&c) {
                        sib += 1;
                    }
                }
            }
            held = parents;
        }
        leaves * t.leaf_bytes + 32 * sib
    }

    /// A toy file: 100 B header, then a tree part of 40 B fixed + L2 bytes.
    fn toy(indices: Vec<u64>) -> (Vec<u8>, Tree) {
        let t = Tree { depth: 6, shift: 1, leaf_bytes: 16, indices };
        let n = 100 + 40 + l2(&t) as usize;
        (vec![7u8; n], t)
    }

    fn parse(buf: &[u8], t: &Tree) -> ParseMap {
        let mut pm = ParseMap::new("toy.bin", buf.len());
        let mut r = Reader::new(buf);
        let a = r.remaining();
        r.take(100).unwrap();
        pm.part("hdr", a, r.remaining(), None).unwrap();
        let a = r.remaining();
        r.take(a).unwrap();
        pm.part("c2p", a, r.remaining(), Some(t.clone())).unwrap();
        pm.finish().unwrap();
        pm
    }

    #[test]
    fn the_map_tiles_the_file_and_carries_the_derived_indices() {
        let (buf, t) = toy(vec![3, 9, 40, 41, 7]);
        let pm = parse(&buf, &t);
        assert_eq!(pm.parts().len(), 2);
        assert_eq!(pm.parts()[0].length + pm.parts()[1].length, buf.len() as u64);
        let j = pm.to_json();
        assert!(j.contains("\"indices\": [3, 9, 40, 41, 7]") && j.contains("\"leaf_bytes\": 16"));
        assert!(j.starts_with("{\"file\": \"toy.bin\", \"size\": "));
        if let Ok(d) = std::env::var("FASR_PARSE_MAP_OUT") {
            let dir = std::path::Path::new(&d);
            parse(&buf, &t).write(&dir.join("a.map.json")).unwrap();
            let (b2, t2) = toy(vec![1, 2, 30, 50, 63]);
            parse(&b2, &t2).write(&dir.join("b.map.json")).unwrap();
        }
    }

    #[test]
    fn a_gap_or_a_short_cover_is_refused() {
        let mut pm = ParseMap::new("x", 10);
        assert!(pm.part("a", 10, 6, None).is_ok());
        assert!(pm.part("b", 5, 0, None).is_err(), "gap of 1 byte");
        assert!(pm.finish().is_err());
        assert!(pm.part("bad name", 6, 0, None).is_err());
        assert!(pm.part("b", 6, 0, None).is_ok());
        assert!(pm.finish().is_ok());
    }
}

//! Preserve normal first-step/second-step/handoff guards around an opt-in pair.
use super::*;
use crate::private_training::tiny_transformer_package::concurrent::{ArithmeticPair, PairMode};

impl PreparedChain {
    pub fn prove_next_arithmetic_pair(
        &mut self,
        step: usize,
        mode: PairMode,
    ) -> Result<ArithmeticPair, Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        self.poisoned = true;
        if self.linked || step > 1 {
            return Err(Error::Order);
        }
        let expected = usize::from(self.steps[0].next_event().is_none());
        if expected != step {
            return Err(Error::Order);
        }
        let pair = self.steps[step].prove_next_arithmetic_pair(mode)?;
        self.poisoned = false;
        Ok(pair)
    }
}

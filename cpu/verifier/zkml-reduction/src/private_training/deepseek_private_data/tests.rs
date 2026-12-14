use super::*;
use crate::goldilocks::Goldilocks as B;

fn synthetic_input()->Vec<u32> {public_synthetic_input(Profile::Full)}

#[test]
fn private_byte_octal_accepts_zero_extremes_rejects_tampering_and_is_fixed_program() {
    let m=DataMachine::new(Profile::OctalPilot);let mut reference=None;
    for byte in [0u32,10,106,127,128,255] {
        let input=[byte,byte>>6,(byte>>3)&7,byte&7];let cells=m.evaluate(&input).unwrap();let (c,ports)=m.compile_packet(0,&cells).unwrap();c.check().unwrap();
        assert_eq!(ports.len(),m.plan().unwrap().parts[0].ports.len());
        if let Some(program)=&reference{assert_eq!(program,&c.program);}else{reference=Some(c.program.clone());}
        let mut wrong=input;wrong[3]^=1;assert!(m.numerical_check(&wrong).is_err());
        let mut changed=c;let output=*ports.last().unwrap();changed.witness[output]+=B::from(1u32);assert!(changed.check().is_err());
    }
    assert!(m.numerical_check(&[256,0,0,0]).is_err());
}
#[test]
fn fixed_join_compacts_private_lengths_and_rejects_padding_or_length_swap() {
    let m=DataMachine::new(Profile::JoinPilot);
    for input in [[2,1,2,65,0,0,0,66,67,0,0],[2,3,1,70,71,72,0,73,0,0,0]] {
        let c=m.evaluate(&input).unwrap();m.numerical_check(&input).unwrap();
        let out=m.output_nodes().iter().map(|&n|c[n]).collect::<Vec<_>>();
        let expected=if input[1]==1 {vec![65,10,66,67,0,0,0,0,4]}else{vec![70,71,72,10,73,0,0,0,5]};assert_eq!(out,expected);
        let mut bad=input;bad[6]=1;assert!(m.numerical_check(&bad).is_err());
    }
}
#[test]
fn loader_state_is_private_raw_fixed_and_both_handoffs_are_constrained() {
    let m=DataMachine::new(Profile::LoaderPilot);
    let p=m.plan().unwrap();let mut reference=None;
    for second in [8u32,9,100,6136] {
        let input=[0,second,0,0,0,0,0,second];let c=m.evaluate(&input).unwrap();m.numerical_check(&input).unwrap();
        let after=m.exports.loaders.iter().map(|nodes|nodes.iter().map(|&n|c[n]).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert_eq!(after,vec![vec![1,second,0,0,0,second],vec![2,second+8,0,1,0,second]]);
        let compiled=m.compile_packet(0,&c).unwrap().0;
        if let Some(program)=&reference{assert_eq!(program,&compiled.program);}else{reference=Some(compiled.program);}
        let mut bad=input;bad[3]=1;assert!(m.numerical_check(&bad).is_err());
    }
    assert!(p.nodes<100);
}
#[test]
fn full_fixed_relation_numeric_checks_membership_padding_labels_and_earliest_window() {
    let m=DataMachine::full();let input=synthetic_input();let cells=m.evaluate(&input).unwrap();let plan=m.plan().unwrap();
    plan.coverage().unwrap();assert!(plan.nodes<1<<20);assert!(plan.parts.len()<65536);
    m.numerical_check(&input).unwrap();
    for (step,nodes) in m.exports.batches.iter().enumerate(){
        let batch=nodes.iter().map(|&n|cells[n]).collect::<Vec<_>>();assert_eq!(batch.len(),27);assert_eq!(batch[0],step as u32);assert_eq!(batch[2],8);
        assert_eq!(&batch[BATCH_LABELS..BATCH_LABELS+7],&batch[BATCH_TOKENS+1..BATCH_TOKENS+8]);assert_eq!(batch[BATCH_LABELS+7],0);
        assert_eq!(&batch[BATCH_MASK..],&[1,1,1,1,1,1,1,0]);
    }
    // Offset+1 remains an in-bounds window; only exact earliest selection is
    // approved. Update the incoming loader consistently to avoid a cheap
    // loader-only rejection standing in for this schedule check.
    let mut wrong=input.clone();wrong[OFFSETS+1]+=1;wrong[DATASET_WORDS+5]+=1;
    let wcells=m.evaluate(&wrong).unwrap();let final_part=(m.nodes()-1-m.inputs())/PACKET_NODES;
    assert!((final_part.saturating_sub(1)..=final_part).any(|i|m.compile_packet(i,&wcells).unwrap().0.check().is_err()));
    // The first record has length64, so byte64 must be zero before LF is
    // inserted by the circuit. No later host reconstruction can substitute it.
    wrong=input.clone();wrong[BYTES+64]=1;let wcells=m.evaluate(&wrong).unwrap();
    assert!(plan.parts.iter().enumerate().any(|(i,_)|m.compile_packet(i,&wcells).unwrap().0.check().is_err()));
    wrong=input;wrong[OCTAL+100]^=1;let wcells=m.evaluate(&wrong).unwrap();
    assert!(plan.parts.iter().enumerate().any(|(i,_)|m.compile_packet(i,&wcells).unwrap().0.check().is_err()));
}

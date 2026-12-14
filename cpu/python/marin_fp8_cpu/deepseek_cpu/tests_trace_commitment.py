"""Trace metadata tests; opaque fixture roots never stand for proof evidence."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from .registration import (RegistrationError, NativePCSClient, build_registration, build_step_record,
                           canonical_bytes, digest, object_root, state_roots)
from . import trace_commitment as trace


def layout(count=3):
    return {"schema": trace.LAYOUT_SCHEMA, "profile_id": "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2",
            "plan_sha256": "ab" * 32, "entries": [{"semantic_id": "step/eqn-0/result-0", "primitive": "copy",
            "scope": "unit-fixture", "phase": "forward", "role": "output", "dtype": "f32", "shape": [count],
            "offset": 0, "count": count, "encoding": "raw-u32"}]}


def opaque_trace(header, policy, version=1):
    pages = []
    for index in range(policy["page_count"]):
        count = min(trace.PAGE_DATA_WORDS, policy["logical_words"] - index * trace.PAGE_DATA_WORDS)
        pages.append({"index": index, "offset": index * trace.PAGE_DATA_WORDS, "count": count,
            "native": {"scheme": "native-hiding-pcs-v1", "root": hashlib.sha256(f"unit-trace-{version}-{index}".encode()).hexdigest(),
            "variables": 15, "hide": True, "queries": 896, "opening_cap": 5, "dtype": "u32",
            "shape": [trace.PREFIX_WORDS + count], "logical_words": trace.PREFIX_WORDS + count}})
    return trace.aggregate_descriptor(header, policy, pages)


class TraceEncodingTests(unittest.TestCase):
    def test_previous_callback_execution_profile_is_rejected(self):
        current = layout()
        trace.validate_layout(current)
        previous = deepcopy(current)
        previous["profile_id"] = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v1"
        with self.assertRaises(RegistrationError):
            trace.validate_layout(previous)

    def test_fixed_layout_census_and_policy_no_silent_cap_changes(self):
        policy = trace.make_trace_policy(layout(trace.PAGE_DATA_WORDS + 1))
        self.assertEqual(policy["page_count"], 2)
        self.assertEqual(policy["page_data_words"], 16360)
        self.assertEqual(trace.trace_policy({"trace_protocol": policy}), policy)
        for key, value in [("page_count", 1), ("logical_words", 1), ("page_data_words", 32744),
                           ("capture_mode", "original-native-internals")]:
            bad = deepcopy(policy); bad[key] = value
            with self.assertRaises(RegistrationError): trace.trace_policy({"trace_protocol": bad})
        with self.assertRaises(RegistrationError): trace.make_trace_policy(layout(trace.MAX_PAGES * trace.PAGE_DATA_WORDS + 1))

    def test_type_bits_and_every_zero_preserved(self):
        words = [0, 0x80000000, 1]
        self.assertEqual(trace.validate_words(layout(), words), words)
        self.assertNotEqual(trace.words_sha256(words), trace.words_sha256([0, 0, 1]))
        self.assertEqual(trace.validate_words(layout(), [0xff800000, 0x7fc01234, 0x7f800000]), [0xff800000, 0x7fc01234, 0x7f800000])
        for bad in ([False, 0, 0], [1.0, 0, 0], [0, 0]):
            with self.assertRaises(RegistrationError): trace.validate_words(layout(), bad)
        bf = layout(); bf["entries"][0].update(dtype="bf16", encoding="bf16-expanded-f32-u32")
        self.assertEqual(trace.validate_words(bf, [0x80000000, 0x00010000, 0]), [0x80000000, 0x00010000, 0])
        self.assertEqual(trace.validate_words(bf, [0xff800000, 0x7fc10000, 0]), [0xff800000, 0x7fc10000, 0])
        with self.assertRaises(RegistrationError): trace.validate_words(bf, [1, 0, 0])

    def test_layout_order_shape_duplicate_and_slice_refusals(self):
        for edit in (lambda d:d["entries"][0].update(offset=1), lambda d:d["entries"][0].update(count=2),
                     lambda d:d["entries"].append(deepcopy(d["entries"][0]))):
            bad=layout(); edit(bad)
            with self.assertRaises(RegistrationError): trace.validate_layout(bad)
        policy=trace.make_trace_policy(layout(trace.PAGE_DATA_WORDS+2))
        selected=trace.trace_slice(policy,"step/eqn-0/result-0",start=trace.PAGE_DATA_WORDS-1,count=3)
        self.assertEqual(selected["spans"],[{"page":0,"native_offset":16383,"count":1},{"page":1,"native_offset":24,"count":2}])
        for name,start,count in [("missing",0,1),("step/eqn-0/result-0",True,1),("step/eqn-0/result-0",0,0),
                                 ("step/eqn-0/result-0",trace.PAGE_DATA_WORDS+1,2)]:
            with self.assertRaises(RegistrationError):trace.trace_slice(policy,name,start=start,count=count)

    def test_descriptor_binds_header_layout_page_order_and_geometry(self):
        policy=trace.make_trace_policy(layout(trace.PAGE_DATA_WORDS+1))
        header={"logical_words":policy["logical_words"],"run_id":"cd"*32,"step":1}
        value=opaque_trace(header,policy)
        self.assertEqual(trace.validate_trace_descriptor(value,header,policy),value)
        for edit in (lambda d:d["header"].update(step=2),lambda d:d["pages"].reverse(),
                     lambda d:d["pages"][0]["native"].update(hide=False),
                     lambda d:d["pages"][0]["native"].update(variables=16),
                     lambda d:d["pages"][1]["native"].update(root=d["pages"][0]["native"]["root"])):
            bad=deepcopy(value);edit(bad)
            with self.assertRaises(RegistrationError):trace.validate_trace_descriptor(bad,header,policy)
        prefix=trace.page_prefix(header,policy["layout_sha256"],0,0,trace.PAGE_DATA_WORDS)
        self.assertEqual(len(prefix),24)
        self.assertEqual(prefix[4:8],[0,0,trace.PAGE_DATA_WORDS,policy["logical_words"]])


class TraceNotaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .tests_registration import DATA, SOURCE, PROFILE
        from . import dataset_s8
        if SOURCE is None:
            raise unittest.SkipTest("set DEEPSEEK_SOURCE_SHARD to the actual pinned source")
        cls.data=dataset_s8.load_public_dataset(data_dir=DATA,source_shard=SOURCE)
        cls.recipe=json.loads(PROFILE.read_text());cls.recipe["trace_protocol"]=trace.make_trace_policy(layout())

    def setup_notary(self,journal_path=None):
        from .tests_registration import initial_state,opaque_test_descriptors
        from .verifier import RegistryVerifier
        before=initial_state(self.data);private=opaque_test_descriptors(before,0)
        registration=build_registration("cd"*32,self.recipe,self.data.to_payload(),before,private_commitments=private)
        verifier=RegistryVerifier(self.recipe,self.data,journal_path=journal_path);self.addCleanup(verifier.close)
        verifier.register(registration)
        return verifier,registration,before,private

    def next_record(self,verifier,registration,before,private):
        from .tests_registration import opaque_test_descriptors
        batch=verifier.expected_batch();step=len(verifier.records)+1;after=deepcopy(before)
        after["loader"]=deepcopy(batch["cursor_after"])
        after["counters"]["words_hex"]=[f"{int(w,16)+1:08x}" for w in before["counters"]["words_hex"]]
        outgoing=opaque_test_descriptors(after,step)
        previous=digest(verifier.records[-1]) if verifier.records else digest(registration)
        policy=self.recipe["trace_protocol"]
        header=trace.make_trace_header(registration,previous,step,state_roots(before,private),state_roots(after,outgoing),object_root("batch",batch),policy)
        descriptor=opaque_trace(header,policy,step)
        record=build_step_record(registration,previous,step,before,batch,after,incoming_private=private,outgoing_private=outgoing,trace_commitment=descriptor)
        return record,after,outgoing

    def test_two_ordered_eight_object_records_and_private_exclusion(self):
        from .verifier import VerificationError
        verifier,registration,before,private=self.setup_notary()
        self.assertEqual(registration["object_count"],9)
        for step in (1,2):
            record,before,private=self.next_record(verifier,registration,before,private)
            receipt=verifier.append_step(record)
            self.assertEqual(record["new_object_count"],8)
            self.assertEqual(receipt["capture_mode"],trace.CAPTURE_MODE)
            self.assertNotIn(b'"words"',canonical_bytes(record))
            self.assertEqual(receipt["proof_status"],"pending")
            expected=verifier.trace_packet_expected(step,"master-bf16-cast-v1")
            self.assertEqual(expected["binding"]["record_digest"],digest(record))
            self.assertEqual(expected["trace_pages"][0]["descriptor"],record["trace_commitment"]["pages"][0]["native"])
            self.assertEqual(expected["masters_root"]["root"],record["incoming_roots"]["masters"])
            with self.assertRaises(VerificationError):verifier.trace_packet_expected(step,"caller-chosen-program")
            with self.assertRaises(VerificationError):verifier.verify_trace_packet(step,"master-bf16-cast-v1",b"caller-boolean-is-not-a-proof")
        with self.assertRaises(VerificationError):verifier.finish_training()

    def test_coherent_header_root_and_layout_substitutions_poison(self):
        from .verifier import VerificationError
        for field,value in [("run_id","ef"*32),("step",2),("previous_digest","ab"*32),("layout_sha256","00"*32)]:
            verifier,registration,before,private=self.setup_notary()
            record,_,_=self.next_record(verifier,registration,before,private)
            bad=deepcopy(record);descriptor=bad["trace_commitment"];descriptor["header"][field]=value
            # Even a coherently rehashed descriptor may not change external context.
            changed=trace.aggregate_descriptor(descriptor["header"],self.recipe["trace_protocol"],descriptor["pages"])
            bad["trace_commitment"]=changed
            with self.assertRaises((RegistrationError,VerificationError)):verifier.append_step(bad)
            with self.assertRaises(VerificationError):verifier.append_step(record)

    def test_replay_revalidates_trace_records_and_seven_source_pins(self):
        from .verifier import RegistryVerifier, _source_fingerprints
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"notary.journal"
            verifier,registration,before,private=self.setup_notary(path)
            record,_,_=self.next_record(verifier,registration,before,private);verifier.append_step(record);verifier.close()
            restored=RegistryVerifier(self.recipe,self.data,journal_path=path);self.addCleanup(restored.close)
            self.assertEqual(restored.records,[record])
        self.assertEqual(set(_source_fingerprints(True)),{"registration.py","verifier.py","proof_journal.py","dataset.py","dataset_s8.py","trace_capture.py","trace_commitment.py"})

    def test_durable_abort_marker_refuses_journal_restart(self):
        from .verifier import RegistryVerifier,VerificationError
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"notary.journal"
            verifier,registration,before,private=self.setup_notary(path)
            for _ in (1,2):
                record,before,private=self.next_record(verifier,registration,before,private);verifier.append_step(record)
            verifier._journal.append("abort",{"schema":"deepseek-proof-attempt-aborted-v1","registration_digest":digest(registration)})
            verifier.close()
            with self.assertRaises(VerificationError):RegistryVerifier(self.recipe,self.data,journal_path=path)


class TraceAuditMetadataTests(unittest.TestCase):
    """Only exercises the metadata auditor; no fixture is proof evidence."""
    def auditor(self):
        from .verifier import RegistryVerifier
        value=RegistryVerifier.__new__(RegistryVerifier)
        original=hashlib.sha256(b"unit-original").hexdigest()
        reserved=hashlib.sha256(b"unit-future-original").hexdigest()
        value._allocated={original,reserved}
        value._reserved_proof_digests=set(value._allocated)
        value._original_root_geometry={original:15,reserved:15}
        value._proof_root_counts={};value._internal_proof_roots=set();value._proof_auxiliary_digests=set()
        return value,original,reserved

    def receipt(self,original,version,openings=1):
        h=lambda name:hashlib.sha256(f"unit-only-{version}-{name}".encode()).hexdigest()
        return {"program_sha256":hashlib.sha256(b"unit-program").hexdigest(),
            "opening_charges":[{"root":original,"variables":15,"openings":openings,"category":"original"},
                               {"root":h("internal"),"variables":15,"openings":2,"category":"internal"}],
            "auxiliary_digests":[h("mask"),h("code-blind")]}

    def test_global_cap_and_metadata_failure_is_atomic(self):
        from .verifier import VerificationError
        audit,original,_=self.auditor()
        audit._audit_trace_receipt(self.receipt(original,1,3));audit._audit_trace_receipt(self.receipt(original,2,2))
        before=deepcopy(audit._proof_root_counts)
        with self.assertRaises(VerificationError):audit._audit_trace_receipt(self.receipt(original,3,1))
        self.assertEqual(audit._proof_root_counts,before)
        self.assertEqual(audit._proof_root_counts[original],5)

    def test_streamed_graph_headers_share_the_same_global_audit(self):
        audit,original,_=self.auditor();receipt=self.receipt(original,1)
        receipt["graph_sha256"]=receipt.pop("program_sha256")
        receipt["plan_sha256"]=hashlib.sha256(b"unit-public-plan").hexdigest()
        audit._audit_trace_receipt(receipt)
        self.assertIn(receipt["graph_sha256"],audit._reserved_proof_digests)
        self.assertIn(receipt["plan_sha256"],audit._reserved_proof_digests)

    def test_fresh_internal_auxiliary_and_reserved_source_refusals(self):
        from .verifier import VerificationError
        for mode in ("internal-reuse","aux-reuse","future-original-alias","root-charge-duplicate","bool-count"):
            audit,original,reserved=self.auditor();first=self.receipt(original,1);audit._audit_trace_receipt(first)
            second=self.receipt(original,2)
            if mode=="internal-reuse":second["opening_charges"][1]=first["opening_charges"][1]
            elif mode=="aux-reuse":second["auxiliary_digests"][0]=first["auxiliary_digests"][0]
            elif mode=="future-original-alias":second["auxiliary_digests"][0]=reserved
            elif mode=="root-charge-duplicate":second["opening_charges"].append(deepcopy(second["opening_charges"][0]))
            else:second["opening_charges"][0]["openings"]=True
            with self.assertRaises(VerificationError):audit._audit_trace_receipt(second)


class NativeTraceOwnerTests(unittest.TestCase):
    def test_actual_hiding_trace_pages_and_original_owner_lifetime(self):
        binary=os.environ.get("DEEPSEEK_TRACE_PCS_BINARY");sha=os.environ.get("DEEPSEEK_TRACE_PCS_SHA256")
        if not binary or not sha:
            self.skipTest("set DEEPSEEK_TRACE_PCS_BINARY and DEEPSEEK_TRACE_PCS_SHA256 for the new pinned trace owner")
        policy=trace.make_trace_policy(layout(2));header={"layout_sha256":policy["layout_sha256"],"logical_words":2,
              "capture_mode":trace.CAPTURE_MODE,"run_id":"ab"*32,"step":1}
        capture={"schema":"deepseek-private-intermediate-trace-v1","layout":policy["layout"],"words":[0,0x80000000],
                 "provenance":{"baseline_endpoint_bit_equal":True}}
        with NativePCSClient(binary,sha) as owner:
            descriptor=owner.commit_trace(header,policy,capture)
            self.assertTrue(descriptor["pages"][0]["native"]["hide"])
            owner.authenticate_trace(capture,descriptor)
            status=owner.opening_status()
            self.assertFalse(status["proof_phase_started"])
            self.assertEqual(status["opening_counts"],[0])
            changed=deepcopy(capture);changed["words"][1]=0
            with self.assertRaises(RegistrationError):owner.authenticate_trace(changed,descriptor)
            with self.assertRaises(RegistrationError):owner.commit_trace(header,policy,capture)
        with self.assertRaises(RegistrationError):owner.authenticate_trace(capture,descriptor)


class NativeKernelMetadataTests(unittest.TestCase):
    """Fixed public native-case metadata only; no fabricated proof acceptance."""
    @classmethod
    def setUpClass(cls):
        from .tests_registration import DATA,SOURCE,PROFILE
        from . import dataset_s8
        from .dataset import PUBLIC_FIXTURE_DIR
        profile=Path(os.environ.get("DEEPSEEK_TRACE_PROFILE", PUBLIC_FIXTURE_DIR / "TRACE_PROFILE.json"))
        if SOURCE is None or not profile.is_file():
            raise unittest.SkipTest("set DEEPSEEK_SOURCE_SHARD and DEEPSEEK_TRACE_PROFILE to the approved public trace recipe")
        cls.data=dataset_s8.load_public_dataset(data_dir=DATA,source_shard=SOURCE)
        cls.recipe=json.loads(PROFILE.read_text())
        cls.recipe["trace_protocol"]=json.loads(profile.read_text())["trace_protocol"]
        cls.recipe["native_kernel_cases"]=[trace.NATIVE_KERNEL_ID]

    setup_notary=TraceNotaryTests.setup_notary
    next_record=TraceNotaryTests.next_record

    def test_native_expected_is_rebuilt_from_received_records(self):
        from .verifier import VerificationError
        verifier,registration,before,private=self.setup_notary()
        for _ in (1,2):
            record,before,private=self.next_record(verifier,registration,before,private);verifier.append_step(record)
        expected=verifier.native_kernel_expected(1,trace.NATIVE_KERNEL_ID)
        self.assertEqual(expected["binding"]["record_digest"],digest(verifier.records[0]))
        self.assertEqual(expected["stream_limits"],{"max_total_bytes":512<<20,"max_events":64})
        self.assertNotIn("graph",expected);self.assertNotIn("indices",expected)
        self.assertTrue(all("handle" not in p for p in expected["trace_pages"]))
        expected["binding"]["record_digest"]="ef"*32
        self.assertNotEqual(expected,verifier.native_kernel_expected(1,trace.NATIVE_KERNEL_ID))
        with self.assertRaises(VerificationError):verifier.verify_native_kernel(1,trace.NATIVE_KERNEL_ID,"not-a-proof")
        with self.assertRaises(VerificationError):verifier.finish_training(verified=True)

    def test_wrong_case_layout_and_step_refuse(self):
        from .verifier import VerificationError
        self.assertEqual(trace.native_kernel_policy(self.recipe),[trace.NATIVE_KERNEL_ID])
        for kind in ("caller-graph","input-rms-forward",True):
            bad=deepcopy(self.recipe);bad["native_kernel_cases"]=[kind]
            with self.assertRaises(RegistrationError):trace.native_kernel_policy(bad)
        bad=deepcopy(self.recipe);bad["trace_protocol"]=trace.make_trace_policy(layout())
        with self.assertRaises(RegistrationError):trace.native_kernel_policy(bad)
        verifier,registration,before,private=self.setup_notary()
        record,_,_=self.next_record(verifier,registration,before,private);verifier.append_step(record)
        for step in (True,1.0,0,2):
            with self.assertRaises(VerificationError):verifier.native_kernel_expected(step,trace.NATIVE_KERNEL_ID)

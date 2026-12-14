"""Preparation-only privacy contract for the fixed tiny compiled CPU profile.

This module validates metadata and a prover-private envelope. It does not
register commitments, run training, verify private input relations, or establish
whole-transcript privacy. Public output is fixed, never a projection of a secret
fixture. The existing public-data registration APIs are deliberately separate.
"""
from __future__ import annotations

from copy import deepcopy
import json


CONTRACT_SCHEMA = "tiny792-cpu-privacy-contract-v1"
PRIVATE_FIXTURE_SCHEMA = "tiny792-private-cpu-fixture-v1"
PREPARATION_STATUS_SCHEMA = "tiny792-private-cpu-preparation-status-v1"
NUMERICAL_REFERENCE_PROFILE = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2"
MAX_PUBLIC_JSON_BYTES = 32 << 10
MAX_PRIVATE_JSON_BYTES = 512 << 10
MAX_PRIVATE_TREE_NODES = 100000
MAX_PRIVATE_TREE_DEPTH = 24
RECORD_SLOTS = 8
BYTES_PER_RECORD = 256
MAX_VALID_BYTES_PER_RECORD = BYTES_PER_RECORD - 1
MAX_OCTAL_SYMBOLS = RECORD_SLOTS * BYTES_PER_RECORD * 3
TRAINING_STEPS = 2
SEQUENCE_LENGTH = 8
PRIVATE_FIXTURE_FIELDS = frozenset((
    "schema", "architecture", "sampler", "entropy", "provenance", "dataset",
    "batches", "initial_state",
))
PRIVATE_STATE_ROLES = ("masters", "m", "v", "counters", "lr", "rng", "loader")


class PrivacyContractError(ValueError):
    """A fixed diagnostic that never includes a supplied key or secret value."""


_ARCHITECTURE = {
    "family": "marin-tiny-dense-llama",
    "parameters": 792,
    "layers": 1,
    "hidden_width": 8,
    "mlp_width": 16,
    "vocabulary": 8,
    "query_heads": 1,
    "key_value_heads": 1,
    "tied_embeddings": False,
    "linear_bias": False,
    "normalization": "rmsnorm-with-gains",
    "activation": "silu-gated-mlp",
    "attention": "causal",
    "position_encoding": "rope",
}

_CONTRACT = {
    "schema": CONTRACT_SCHEMA,
    "scope": "steps-1-2-contract-and-private-fixture-preparation-only",
    "architecture": _ARCHITECTURE,
    "verification_policy": {
        "numerical_reference_profile": NUMERICAL_REFERENCE_PROFILE,
        "execution_backend": "compiled-cpu",
        "initial_weight_statement": "given-finite-fp32-W0",
        "projection_operand_format": "E4M3FN-forward-dX-dW",
        "projection_product": "ozaki-I-exact-integer-dot-with-declared-RNE32-epilogue",
        "remaining_model_arithmetic": "pinned-native-BF16-FP32",
        "master_and_moment_storage": "FP32",
        "optimizer_arithmetic": "pinned-FP32-AdamW-and-clipping",
        "proof_order": "commit-each-step-then-prove-after-both-steps",
        "sampling": "none",
        "public_fixed_constants": "existing-reference-constants-are-known-not-secret",
        "hidden_chosen_parameters": "require-future-private-wires-and-policy-checks",
    },
    "fixed_protocol_geometry": {
        "training_step_slots": TRAINING_STEPS,
        "batch_size": 1,
        "sequence_length": SEQUENCE_LENGTH,
        "record_slots": RECORD_SLOTS,
        "bytes_per_record": BYTES_PER_RECORD,
        "maximum_valid_bytes_per_record": MAX_VALID_BYTES_PER_RECORD,
        "maximum_octal_symbols": MAX_OCTAL_SYMBOLS,
        "preprocessing": "exact-UTF8-bytes-to-three-octal-symbols-per-byte-no-normalization",
        "record_join": "literal-LF-between-valid-records-in-the-private-selected-order",
        "data_order": "offset-zero-then-earliest-nonoverlapping-eight-symbol-window-covering-missing-unmasked-IDs",
        "padding": "fixed-record-slots-and-byte-slots-private-valid-lengths",
        "labels": "left-shifted-token-IDs-with-final-masked-zero-label",
        "loss_mask": "seven-valid-supervised-positions-and-one-masked-final-position",
    },
    "classification": {
        "public_training_content": ["architecture"],
        "public_protocol_information": [
            "fixed-verification-policy-and-implementation-identity",
            "fixed-protocol-and-padding-geometry",
            "future-hiding-commitment-descriptors-and-context-bindings",
            "future-proof-messages",
        ],
        "prover_private": [
            "dataset-records-counts-lengths-selection-and-order",
            "dataset-source-provenance-and-content-fingerprints",
            "token-batches-labels-masks-and-membership-paths",
            "initial-and-updated-master-weights",
            "optimizer-state-and-gradients",
            "initialization-and-training-entropy-seeds-and-RNG-state",
            "loader-positions-shuffle-state-and-counters",
            "learning-rate-state-and-chosen-recipe-parameters",
            "intermediates-losses-norms-quantization-statistics-and-diagnostics",
            "raw-private-content-hashes-and-private-artifact-paths",
        ],
        "fixed_rule_caveat": "values-implied-by-public-rules-or-already-disclosed-are-not-made-secret",
        "metadata_caveat": "timing-aborts-and-final-proof-size-leakage-need-later-transcript-review",
    },
    "preparation_boundary": {
        "public_per_run_manifest": "not-emitted",
        "private_storage": "outside-Git-prover-only-directory-and-files",
        "legacy_public_registration": "not-an-allowed-consumer-of-private-fixtures",
        "private_registration_and_dataset_proofs": "not-installed-by-steps-1-2",
        "private_state_and_recipe_proofs": "not-installed-by-steps-1-2",
        "whole_transcript_privacy": "unestablished-simulator-and-composition-review-required",
        "complete_proof_run": "excluded",
        "GPU_port": "excluded",
    },
}

_PREPARATION_STATUS = {
    "schema": PREPARATION_STATUS_SCHEMA,
    "scope": "private-fixture-preparation-only",
    "proof_status": "not-generated",
    "privacy_status": "not-established",
    "next_stage": "private-registration-and-private-input-proofs",
}


def public_architecture():
    return deepcopy(_ARCHITECTURE)


def public_contract():
    """Return only fixed public policy, never accept a private fixture argument."""
    return deepcopy(_CONTRACT)


def public_preparation_status():
    """A fixed notice, not an acceptance receipt or a fixture fingerprint."""
    return deepcopy(_PREPARATION_STATUS)


def _exact(expected, actual):
    if type(expected) is not type(actual):
        raise PrivacyContractError("public metadata type")
    if type(expected) is dict:
        if len(expected) != len(actual) or set(expected) != set(actual):
            raise PrivacyContractError("public metadata field inventory")
        for key in expected:
            _exact(expected[key], actual[key])
    elif type(expected) is list:
        if len(expected) != len(actual):
            raise PrivacyContractError("public metadata list inventory")
        for left, right in zip(expected, actual):
            _exact(left, right)
    elif expected != actual:
        raise PrivacyContractError("public metadata fixed value")


def validate_public_contract(payload):
    _exact(_CONTRACT, payload)
    return public_contract()


def validate_public_preparation_status(payload):
    _exact(_PREPARATION_STATUS, payload)
    return public_preparation_status()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise PrivacyContractError("duplicate JSON field")
        result[key] = value
    return result


def _reject_number(_value):
    raise PrivacyContractError("floating JSON numbers are not admitted")


def _loads(raw, cap):
    try:
        if type(raw) is str:
            if len(raw) > cap:
                raise PrivacyContractError("JSON input type or size")
            raw = raw.encode("utf-8")
        if type(raw) is not bytes or len(raw) > cap:
            raise PrivacyContractError("JSON input type or size")
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                            parse_float=_reject_number, parse_constant=_reject_number)
    except PrivacyContractError:
        raise
    except (ValueError, UnicodeError, RecursionError, TypeError):
        raise PrivacyContractError("invalid bounded JSON") from None
    return result


def loads_public_contract(raw):
    return validate_public_contract(_loads(raw, MAX_PUBLIC_JSON_BYTES))


def public_contract_bytes():
    return json.dumps(_CONTRACT, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _private_json_guard(payload):
    remaining = MAX_PRIVATE_TREE_NODES
    byte_budget = MAX_PRIVATE_JSON_BYTES

    def charge(count):
        nonlocal byte_budget
        byte_budget -= count
        if byte_budget < 0:
            raise PrivacyContractError("private envelope byte bound")

    def visit(value, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > MAX_PRIVATE_TREE_DEPTH:
            raise PrivacyContractError("private envelope structural bound")
        kind = type(value)
        if kind is dict:
            if len(value) > MAX_PRIVATE_TREE_NODES:
                raise PrivacyContractError("private envelope structural bound")
            charge(2 + max(0, len(value) - 1) + len(value))
            for key, item in value.items():
                if type(key) is not str:
                    raise PrivacyContractError("private envelope key type")
                visit(key, depth + 1)
                visit(item, depth + 1)
        elif kind is list:
            if len(value) > MAX_PRIVATE_TREE_NODES:
                raise PrivacyContractError("private envelope structural bound")
            charge(2 + max(0, len(value) - 1))
            for item in value:
                visit(item, depth + 1)
        elif kind is str:
            try:
                if len(value) > MAX_PRIVATE_JSON_BYTES or len(value.encode("utf-8")) > MAX_PRIVATE_JSON_BYTES:
                    raise PrivacyContractError("private envelope string bound")
                charge(len(json.dumps(value, ensure_ascii=False).encode("utf-8")))
            except UnicodeError:
                raise PrivacyContractError("private envelope string encoding") from None
        elif kind is int:
            if not -(1 << 63) <= value < 1 << 64:
                raise PrivacyContractError("private envelope integer bound")
            charge(len(str(value)))
        elif kind is bool:
            charge(4 if value else 5)
        elif kind is type(None):
            charge(4)
        elif kind not in (bool, type(None)):
            raise PrivacyContractError("private envelope primitive type")

    visit(payload, 0)


def validate_private_fixture_envelope(payload):
    """Structural guard only; private_fixture performs all semantic checks.

    In particular, this function does not turn a fixture into a registration or
    proof. Its distinct schema is rejected by the legacy public-data validators.
    All returned values are prover-private and must never be publicly emitted.
    """
    if type(payload) is not dict or len(payload) != len(PRIVATE_FIXTURE_FIELDS) or set(payload) != PRIVATE_FIXTURE_FIELDS:
        raise PrivacyContractError("private fixture envelope fields")
    if type(payload["schema"]) is not str or payload["schema"] != PRIVATE_FIXTURE_SCHEMA:
        raise PrivacyContractError("private fixture envelope version")
    _exact(_ARCHITECTURE, payload["architecture"])
    for key in ("sampler", "entropy", "provenance", "dataset", "initial_state"):
        if type(payload[key]) is not dict:
            raise PrivacyContractError("private fixture object type")
    if type(payload["batches"]) is not list or len(payload["batches"]) != TRAINING_STEPS:
        raise PrivacyContractError("private fixture batch inventory")
    state = payload["initial_state"]
    if len(state) != len(PRIVATE_STATE_ROLES) or set(state) != set(PRIVATE_STATE_ROLES):
        raise PrivacyContractError("private fixture state-role inventory")
    _private_json_guard(payload)
    return deepcopy(payload)


def loads_private_fixture_envelope(raw):
    return validate_private_fixture_envelope(_loads(raw, MAX_PRIVATE_JSON_BYTES))

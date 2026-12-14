"""Privacy boundary regressions; synthetic payloads are not real fixture data."""
import json
import unittest

from .private_contract import (
    MAX_PRIVATE_JSON_BYTES, MAX_PUBLIC_JSON_BYTES, PRIVATE_FIXTURE_SCHEMA,
    PRIVATE_STATE_ROLES, PrivacyContractError, loads_private_fixture_envelope,
    loads_public_contract, public_architecture, public_contract,
    public_contract_bytes, public_preparation_status,
    validate_private_fixture_envelope, validate_public_contract,
    validate_public_preparation_status,
)


def synthetic_envelope():
    return {
        "schema": PRIVATE_FIXTURE_SCHEMA,
        "architecture": public_architecture(),
        "sampler": {}, "entropy": {}, "provenance": {}, "dataset": {},
        "batches": [{}, {}],
        "initial_state": {role: {} for role in PRIVATE_STATE_ROLES},
    }


class PublicContractTests(unittest.TestCase):
    def test_public_contract_is_fixed_and_separate_from_private_fixture(self):
        value = public_contract()
        self.assertEqual(loads_public_contract(public_contract_bytes()), value)
        self.assertEqual(value["architecture"]["parameters"], 792)
        self.assertEqual(value["fixed_protocol_geometry"]["maximum_octal_symbols"], 6144)
        original = public_contract_bytes()
        for text in ("synthetic fixture A", "synthetic fixture B"):
            private = synthetic_envelope()
            private["entropy"] = {"synthetic_private_marker": text}
            validate_private_fixture_envelope(private)
            self.assertEqual(public_contract_bytes(), original)
            self.assertNotIn(text.encode(), original)
        value["architecture"]["parameters"] = 1
        self.assertEqual(public_architecture()["parameters"], 792)

    def test_unknown_nested_fields_and_secret_values_are_not_exported_or_echoed(self):
        secret = "synthetic-private-marker-do-not-export"
        for location in (None, "architecture", "verification_policy", "fixed_protocol_geometry",
                         "classification", "preparation_boundary"):
            candidate = public_contract()
            parent = candidate if location is None else candidate[location]
            parent[secret] = {"value": secret}
            with self.subTest(location=location), self.assertRaises(PrivacyContractError) as caught:
                validate_public_contract(candidate)
            self.assertNotIn(secret, str(caught.exception))
        candidate = public_contract()
        candidate["verification_policy"]["execution_backend"] = secret
        with self.assertRaises(PrivacyContractError) as caught:
            validate_public_contract(candidate)
        self.assertNotIn(secret, str(caught.exception))

    def test_wrong_types_boolean_integers_and_numeric_coercions_are_refused(self):
        for value in (True, 8.0, "8", None):
            candidate = public_contract()
            candidate["fixed_protocol_geometry"]["sequence_length"] = value
            with self.subTest(value_type=type(value).__name__), self.assertRaises(PrivacyContractError):
                validate_public_contract(candidate)
        candidate = public_contract()
        candidate["architecture"]["linear_bias"] = 0
        with self.assertRaises(PrivacyContractError): validate_public_contract(candidate)

    def test_public_json_duplicates_nonfinite_numbers_and_size_are_refused(self):
        for raw in (b'{"schema":"a","schema":"b"}',
                    b'{"architecture":{"parameters":792,"parameters":1}}',
                    b'{"secret":NaN}', b'{"secret":Infinity}',
                    b'{"secret":1.0}', b'{"secret":1e10000}',
                    b'[]', b'{} trailing', b'\xff', b' ' * (MAX_PUBLIC_JSON_BYTES + 1)):
            with self.subTest(case=raw[:20]), self.assertRaises(PrivacyContractError):
                loads_public_contract(raw)

    def test_preparation_status_cannot_become_a_success_receipt(self):
        status = public_preparation_status()
        self.assertEqual(validate_public_preparation_status(status), status)
        self.assertEqual(status["privacy_status"], "not-established")
        for key, value in (("verified", True), ("fixture_path", "synthetic-private-path"),
                           ("loss_words", ["synthetic-private-word"]),
                           ("fixture_sha256", "1" * 64)):
            with self.subTest(key=key), self.assertRaises(PrivacyContractError):
                validate_public_preparation_status({**status, key: value})
        with self.assertRaises(PrivacyContractError):
            validate_public_preparation_status({**status, "privacy_status": "verified"})


class PrivateEnvelopeTests(unittest.TestCase):
    def test_private_envelope_is_not_a_legacy_dataset_or_registration(self):
        from .registration import RegistrationError, object_root
        value = synthetic_envelope()
        checked = validate_private_fixture_envelope(value)
        self.assertEqual(checked, value)
        with self.assertRaises(RegistrationError): object_root("dataset", checked)
        with self.assertRaises(PrivacyContractError):
            validate_private_fixture_envelope({"schema": "deepseek-public-dataset-s8-v1"})
        with self.assertRaises(PrivacyContractError): validate_public_contract(checked)

    def test_private_envelope_requires_exact_roles_and_geometry(self):
        for mutation in ("missing-moments", "public-registration-field", "wrong-architecture", "three-batches"):
            candidate = synthetic_envelope()
            if mutation == "missing-moments": del candidate["initial_state"]["m"]
            elif mutation == "public-registration-field": candidate["objects"] = {}
            elif mutation == "wrong-architecture": candidate["architecture"]["parameters"] = True
            else: candidate["batches"].append({})
            with self.subTest(mutation=mutation), self.assertRaises(PrivacyContractError):
                validate_private_fixture_envelope(candidate)

    def test_private_json_unknown_primitives_bounds_and_errors_do_not_echo_secrets(self):
        marker = "synthetic-sensitive-value"
        for bad in (float("nan"), float("inf"), 1.0, 1 << 64, b"bytes-not-json",
                    marker * (MAX_PRIVATE_JSON_BYTES // len(marker) + 1), "\ud800"):
            candidate = synthetic_envelope()
            candidate["entropy"] = {"synthetic": bad}
            with self.subTest(bad_type=type(bad).__name__), self.assertRaises(PrivacyContractError) as caught:
                validate_private_fixture_envelope(candidate)
            self.assertNotIn(marker, str(caught.exception))
        deeply_nested = 0
        for _ in range(26): deeply_nested = [deeply_nested]
        candidate = synthetic_envelope(); candidate["entropy"] = {"nested": deeply_nested}
        with self.assertRaises(PrivacyContractError): validate_private_fixture_envelope(candidate)
        for key in ("x" * (MAX_PRIVATE_JSON_BYTES + 1), "\ud800"):
            candidate = synthetic_envelope(); candidate["entropy"] = {key: "synthetic"}
            with self.assertRaises(PrivacyContractError): validate_private_fixture_envelope(candidate)
        candidate = synthetic_envelope()
        candidate["entropy"] = {"repeated": ["x" * 1024] * 1024}
        with self.assertRaises(PrivacyContractError): validate_private_fixture_envelope(candidate)
        with self.assertRaises(PrivacyContractError):
            loads_private_fixture_envelope(b'{"schema":"a","schema":"b"}')
        self.assertEqual(loads_private_fixture_envelope(json.dumps(synthetic_envelope())), synthetic_envelope())


if __name__ == "__main__": unittest.main()

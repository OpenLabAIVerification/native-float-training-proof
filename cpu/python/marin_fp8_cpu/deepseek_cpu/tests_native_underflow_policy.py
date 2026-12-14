"""Registration/version regressions; numerical evidence uses actual captures separately."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from . import private_registration as p


class NativeUnderflowPolicyTests(unittest.TestCase):
    def protocol(self):
        with patch.object(p, "validate_layout", side_effect=lambda value: (value, p.TRACE_WORDS)), patch.object(
                p, "layout_sha256", return_value=p.TRACE_LAYOUT_SHA256):
            return p.protocol_metadata({}, training_policy=deepcopy(p.REQUIRED_TRAINING_POLICY))

    def test_fixed_native_policy_is_explicit_and_versioned(self):
        policy = p.REQUIRED_TRAINING_POLICY
        self.assertEqual(policy["schema"], "tiny792-private-required-training-policy-v2")
        self.assertEqual(policy["factory"], "tiny792-private126-s8-two-step-v2")
        self.assertEqual(policy["relation_id"], "tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v2")
        self.assertEqual(policy["native_arithmetic_policy"], "darwin-arm64-native-fp32-ftz-before-round-v1")

    def test_old_and_modified_policies_are_rejected_before_registration(self):
        current = p.REQUIRED_TRAINING_POLICY
        for field, value in (("schema", "tiny792-private-required-training-policy-v1"),
                             ("factory", "tiny792-private126-s8-two-step-v1"),
                             ("relation_id", "tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v1"),
                             ("native_arithmetic_policy", "gradual-rne-then-ftz")):
            changed = deepcopy(current)
            changed[field] = value
            with patch.object(p, "validate_layout", side_effect=lambda layout: (layout, p.TRACE_WORDS)), patch.object(
                    p, "layout_sha256", return_value=p.TRACE_LAYOUT_SHA256):
                with self.assertRaises(p.PrivateRegistrationError):
                    p.protocol_metadata({}, training_policy=changed)
        changed = deepcopy(current)
        del changed["native_arithmetic_policy"]
        with patch.object(p, "validate_layout", side_effect=lambda layout: (layout, p.TRACE_WORDS)), patch.object(
                p, "layout_sha256", return_value=p.TRACE_LAYOUT_SHA256):
            with self.assertRaises(p.PrivateRegistrationError):
                p.protocol_metadata({}, training_policy=changed)

    def test_protocol_copies_the_versioned_policy(self):
        protocol = self.protocol()
        self.assertEqual(protocol["training_policy"], p.REQUIRED_TRAINING_POLICY)
        protocol["training_policy"]["native_arithmetic_policy"] = "changed"
        self.assertEqual(p.REQUIRED_TRAINING_POLICY["native_arithmetic_policy"],
                         "darwin-arm64-native-fp32-ftz-before-round-v1")


if __name__ == "__main__":
    unittest.main()

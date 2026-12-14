"""Only synthetic values; never opens local private fixtures."""
import unittest
from marin_fp8_cpu.deepseek_cpu.private_data_words import (
    encode_dataset_words, encode_batch_words, encode_loader_words,
    DATASET_BYTES, DATASET_OCTAL, DATASET_OFFSETS,
)

class PrivateWordEncoding(unittest.TestCase):
    def dataset(self):
        return {"record_count":4,"records":[{"slot":i,"utf8_length":64 if i<4 else 0,
                "padded_utf8_hex":((b"a"*64+b"\0"*192) if i<4 else bytes(256)).hex(),
                "source_row":999+i,"source_line_sha256":"PRIVATE-NOT-ENCODED"} for i in range(8)],
                "padded_tokens":[0]*6144,"window_offsets":[0,8]}
    def test_dataset_fixed_geometry_omits_provenance(self):
        a=self.dataset();words=encode_dataset_words(a)
        self.assertEqual(len(words),8203);self.assertEqual(words[:9],[4]+[64]*4+[0]*4)
        self.assertEqual(words[DATASET_BYTES],97);self.assertEqual(words[DATASET_BYTES+64],0)
        self.assertEqual(words[DATASET_OCTAL:DATASET_OFFSETS],[0]*6144)
        self.assertEqual(words[DATASET_OFFSETS:],[0,8]);self.assertEqual(encode_dataset_words({"dataset":a}),words)
        a["records"][0]["source_row"]=123;self.assertEqual(encode_dataset_words(a),words)
    def test_batch_loader_headers_and_types(self):
        batch={"index":0,"token_offset":0,"tokens":list(range(8)),"labels":list(range(1,8))+[0],"loss_mask":[1]*7+[0]}
        words=encode_batch_words(batch);self.assertEqual(words,[0,0,8]+list(range(8))+list(range(1,8))+[0]+[1]*7+[0]);self.assertEqual(len(words),27)
        loader={"next_batch":0,"token_offset":0,"epoch":0,"exhausted":False,"window_offsets":[0,8]}
        self.assertEqual(encode_loader_words(loader),[0,0,0,0,0,8])
        loader["exhausted"]=0
        with self.assertRaises(ValueError):encode_loader_words(loader)
        batch["tokens"][0]=True
        with self.assertRaises(ValueError):encode_batch_words(batch)
    def test_malformed_private_geometry_is_rejected(self):
        data=self.dataset();data["records"][0]["padded_utf8_hex"]="00"
        with self.assertRaises(ValueError):encode_dataset_words(data)
        data=self.dataset();data["padded_tokens"][-1]=8
        with self.assertRaises(ValueError):encode_dataset_words(data)

if __name__ == "__main__":unittest.main()

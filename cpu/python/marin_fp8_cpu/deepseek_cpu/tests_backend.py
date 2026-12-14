"""Numerical boundary/oracle checks; no cryptographic acceptance is inferred."""
import os
import unittest
import ml_dtypes
import numpy as np
from .backend import OzakiServer,bf16,code_units,decode_e4,encode_e4,quantize
from .reference import adamw_host

class NumericalTests(unittest.TestCase):
    def test_all_finite_codes_and_native_cast(self):
        codes=np.asarray([c for c in range(256) if c not in (127,255)],dtype=np.uint8)
        raw=decode_e4(codes)
        np.testing.assert_array_equal(encode_e4(raw),codes)
        native=codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        np.testing.assert_array_equal(raw.view(np.uint32),native.view(np.uint32))

    def test_ties_saturation_and_bad_values(self):
        # 1 and1.125 straddle1.0625; lower code's mantissa is even.
        self.assertEqual(int(encode_e4(np.float32(1.0625))),56)
        self.assertEqual(int(encode_e4(np.float32(1.1875))),58)
        self.assertEqual(int(encode_e4(np.float32(1e10))),126)
        with self.assertRaises(ValueError): encode_e4(np.float32(float('nan')))
        with self.assertRaises(ValueError): decode_e4(np.uint8(255))

    def test_online_partial_tiles_zero_and_source_subnormal(self):
        x=np.zeros((2,129),dtype=np.float32);x[0,0]=1;x[0,128]=100
        q=quantize(x)
        self.assertEqual(len(q['groups']),4)
        self.assertNotEqual(q['scales'][0,0],q['scales'][0,128])
        self.assertEqual(q['scales'][1,0],1)
        tiny=quantize(np.asarray([[np.nextafter(np.float32(0),np.float32(1))]],dtype=np.float32))
        self.assertEqual(tiny['groups'][0]['amax_word'],1)
        self.assertEqual(tiny['scales'][0,0],np.float32(2**-126))

    def test_fp32_moment_storage_and_workspace(self):
        w=np.asarray([1.,-2.],dtype=np.float32)
        g=np.asarray([3.,4.],dtype=np.float32)
        zeros=np.zeros(2,dtype=np.float32)
        out,m,v,updates,norm,clipped=adamw_host(w,g,zeros,zeros,0,np.float32(.0006),np.asarray([False,True]))
        self.assertEqual(m.dtype,np.dtype(np.float32))
        self.assertEqual(v.dtype,np.dtype(np.float32))
        self.assertTrue(np.any(m.view(np.uint32)&65535!=0))
        self.assertTrue(np.any(v.view(np.uint32)&65535!=0))
        self.assertEqual(float(norm),5.)
        np.testing.assert_array_equal(clipped,np.asarray([.6,.8],dtype=np.float32))
        self.assertTrue(np.isfinite(out).all())
        out2,m2,v2,*_=adamw_host(out,g,m,v,1,np.float32(.0006),np.asarray([False,True]))
        self.assertFalse(np.array_equal(m,m2))
        self.assertFalse(np.array_equal(v,v2))
        self.assertFalse(np.array_equal(out,out2))

    def test_bf16_rounds_before_output_flush(self):
        raw=np.asarray([0x007fffff,0x807fffff],dtype=np.uint32).view(np.float32)
        np.testing.assert_array_equal(bf16(raw).view(np.uint32),np.asarray([0x00800000,0x80800000],dtype=np.uint32))

    def test_clipping_retains_raw_subnormal_when_norm_below_one(self):
        gradient=np.asarray([1],dtype=np.uint32).view(np.float32)
        zero=np.zeros(1,dtype=np.float32)
        *_,norm,clipped=adamw_host(zero,gradient,zero,zero,0,np.float32(.0006),np.asarray([False]))
        self.assertEqual(int(norm.view(np.uint32)),0)
        self.assertEqual(int(clipped.view(np.uint32)[0]),1)

class ActualOzakiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        binary=os.environ.get('DEEPSEEK_OZAKI_SERVER')
        if not binary: raise unittest.SkipTest('actual Rust server required')
        cls.server=OzakiServer(binary)
    @classmethod
    def tearDownClass(cls): cls.server.close()

    def test_cancellation_and_non_power_of_two(self):
        a=np.asarray([[126,1,254]],dtype=np.uint8)
        b=np.asarray([[126],[1],[126]],dtype=np.uint8)
        raw=self.server.raw_dot(a,b)
        self.assertEqual(float(raw[0,0]),2**-18)

    def test_three_orientations_and_fp32_weight_gradients(self):
        x=np.asarray([[.15,-.22,.31],[.4,-.55,.61]],dtype=np.float32)
        w=np.asarray([[.7,.8,-.9],[-.1,.2,.3]],dtype=np.float32)
        y,qx,qw=self.server.forward(x,w)
        dx,dw=self.server.backward(np.asarray([[.01,-.03],[.07,.09]],dtype=np.float32),qx,qw)
        self.assertEqual(y.shape,(2,2));self.assertEqual(dx.shape,x.shape);self.assertEqual(dw.shape,w.shape)
        self.assertTrue(np.all(y.view(np.uint32)&65535==0))
        self.assertTrue(np.all(dx.view(np.uint32)&65535==0))
        self.assertTrue(np.any(dw.view(np.uint32)&65535!=0))

if __name__=='__main__': unittest.main()

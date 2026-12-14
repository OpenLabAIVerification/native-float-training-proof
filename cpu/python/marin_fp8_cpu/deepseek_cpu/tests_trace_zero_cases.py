"""Numerical edge cases required by the committed-trace profile."""
import unittest
import numpy as np
from .backend import quantize, decode_e4, exact_grid_rne32
from .reference import adamw_host

class ZeroCases(unittest.TestCase):
    def test_all_zero_quantization_uses_unit_scale_and_preserves_signed_zero(self):
        value=np.asarray([[0.0,-0.0],[0.0,-0.0]],dtype=np.float32)
        for weight in (False,True):
            q=quantize(value,weights=weight)
            np.testing.assert_array_equal(q['codes'],np.asarray([[0,128],[0,128]],dtype=np.uint8))
            np.testing.assert_array_equal(q['scales'],np.ones((2,2),dtype=np.float32))
            np.testing.assert_array_equal(np.signbit(decode_e4(q['codes'])),np.signbit(value))
            self.assertTrue(all(g['scale_word']==0x3f800000 for g in q['groups']))

    def test_zero_fresh_optimizer_has_no_nan_or_spurious_update(self):
        z=np.zeros(792,dtype=np.float32)
        result=adamw_host(z,z,z,z,0,np.float32(.0006),np.ones(792,dtype=np.bool_))
        for values in result:
            a=np.asarray(values)
            self.assertTrue(np.isfinite(a).all())
            self.assertTrue((a==0).all())
        self.assertEqual(int(np.asarray(result[4]).view(np.uint32)),0)

    def test_zero_gradient_still_decays_existing_moments(self):
        # Binary-exact inputs and independently pinned FP32 beta words.
        w=np.asarray([1.0],dtype=np.float32)
        g=np.asarray([0.0],dtype=np.float32)
        m=np.asarray([1.0],dtype=np.float32)
        v=np.asarray([1.0],dtype=np.float32)
        neww,newm,newv,updates,norm,clipped=adamw_host(w,g,m,v,1,np.float32(.0006),np.asarray([False]))
        self.assertEqual(int(newm.view(np.uint32)[0]),0x3f666666)
        self.assertEqual(int(newv.view(np.uint32)[0]),0x3f733333)
        self.assertEqual(float(norm),0)
        self.assertEqual(float(clipped[0]),0)
        self.assertLess(float(neww[0]),1.0)
        self.assertLess(float(updates[0]),0)

    def test_mixed_zero_gradient_does_not_imply_zero_weight_update(self):
        w=np.asarray([1.,1.,1.],dtype=np.float32)
        z=np.zeros(3,dtype=np.float32)
        g=np.asarray([0.,0.,.25],dtype=np.float32)
        neww,newm,newv,updates,norm,clipped=adamw_host(w,g,z,z,0,np.float32(.0006),np.asarray([False,True,False]))
        self.assertEqual(float(neww[0]),1.)
        self.assertLess(float(neww[1]),1.)
        self.assertLess(float(neww[2]),1.)
        np.testing.assert_array_equal(clipped,g)
        self.assertEqual(float(norm),.25)
        self.assertEqual(float(newm[0]),0.)
        self.assertEqual(float(newv[0]),0.)

    def test_exact_cancellation_dot_has_positive_zero(self):
        self.assertEqual(exact_grid_rne32(0),0)

if __name__=='__main__': unittest.main()

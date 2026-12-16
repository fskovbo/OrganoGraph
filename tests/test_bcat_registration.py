"""No experimental files required. All locations are XYZ microns."""
import unittest
import warnings

import numpy as np
import pandas as pd

from organograph.projection.nucleus_registration import Registration
from organograph.projection.registration_quality import scan
from organograph.segmentation import volume_conflicts as vc


class TestRegistration(unittest.TestCase):
    def test_explicit_transform_without_mutation(self):
        raw = np.array([[1.,2.,3.],[9.,7.,6.]])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            off = Registration().apply(raw)
        self.assertFalse(np.shares_memory(raw,off))
        reg = Registration([-.5,1.5,0.])
        with self.assertWarnsRegex(UserWarning,'registration ON'):
            trial = reg.apply(raw)
        np.testing.assert_array_equal(raw,off)
        np.testing.assert_array_equal(trial,[[.5,3.5,3.],[8.5,8.5,6.]])
        self.assertEqual(reg.metadata()['offset_xyz_um'],(-.5,1.5,0.))
        for value in [(0,1),(0,1,np.nan),[np.inf,0,1]]:
            with self.assertRaises(ValueError):
                Registration(value)

    def test_translation_recovery_and_dapi_independence(self):
        spacing = np.array([.6,.4,.4])
        origin = np.array([-1.,1.,-2.])
        xyz = np.indices((2,2,2)).reshape(3,-1).T*[13.6,13.6,12.]+[8.,8.,9.]+origin
        expected = np.array([-1.6,.8,-.6])
        z,y,x = np.indices((54,80,80))*spacing[:,None,None,None]
        signal = np.zeros(x.shape)
        for cx,cy,cz in xyz-origin+expected:
            signal += np.exp(-((x-cx)**2+(y-cy)**2+(z-cz)**2)/3.)
        reg = Registration(expected)
        def diagnostic(dapi):
            return scan(5000.-3000.*signal,dapi,xyz,reg,spacing_zyx=spacing,origin_xyz=origin)
        observed = diagnostic(signal)
        empty = diagnostic(np.zeros_like(signal))
        np.testing.assert_allclose(observed['optimum'],expected,atol=.41)
        np.testing.assert_array_equal(empty['contrast'],observed['contrast'])
        self.assertEqual(len(observed['use']),len(xyz))
        self.assertTrue((observed['dapi'][1]>observed['dapi'][0]).all())


class TestReview(unittest.TestCase):
    def setUp(self):
        self.z,self.y,self.x = np.indices((33,81,81))*np.array([.5,.2,.2])[:,None,None,None]
        self.vol = dict(labels=np.ones_like(self.x),label_id=1,spacing_zyx=np.array([.5,.2,.2]),
                        origin_xyz=np.zeros(3))
        self.first = np.array([[4.,8.,8.],[8.,8.,4.]])
        self.second = np.array([[12.,8.,8.],[8.,8.,12.]])
        self.axis = np.array([[0.,0.,1.]]*2)

    def evaluate(self, field, reverse=False):
        self.vol['image'] = field
        a,b = (self.second,self.first) if reverse else (self.first,self.second)
        return vc.sheet_test(self.vol,a,b,self.axis,vc.Review())

    def test_sheet_orientation_and_order(self):
        for coord,key,i in ((self.x,'lateral',0),(self.z,'stack',1)):
            data = 1000+1200*np.exp(-((coord-8.)/.5)**2)
            result = self.evaluate(data)
            self.assertEqual(result.sheet[i],key)
            self.assertEqual(self.evaluate(data,True).sheet[i],key)
            self.assertAlmostEqual(result[key+'_position'][i],.5)

    def test_missing_and_faint_measurements_abstain(self):
        weak = np.exp(-((self.x-8.)/.5)**2)
        for values in (1000+weak, 1000+0*weak):
            self.assertTrue(self.evaluate(values).sheet.eq('indeterminate').all())
        self.vol['labels'][:]=0
        self.assertTrue(self.evaluate(1000+1200*weak).sheet.eq('indeterminate').all())

    def test_no_interventions_or_unsupported_limits(self):
        self.assertFalse(vc.Review().track_deep or vc.Review().use_volume)
        for params in (dict(min_fraction=1.5),dict(max_travel_um=6),dict(min_ratio=.2)):
            with self.assertRaises(ValueError):
                vc.Review(**params)

    def test_deferred_cannot_steal_a_partner(self):
        from unittest.mock import patch
        base = pd.DataFrame(dict(outer=[0],inner=[1],best=[True],likely=[True]))
        new = pd.DataFrame(dict(outer=[0,2],inner=[3,3]))
        t = pd.DataFrame(dict(cell_id=['a','b','c','d']))
        deep = pd.DataFrame(dict(row=[3],accepted=[True]))
        with patch.object(vc.layers,'layer_pairs',return_value=new), patch.object(
                vc.layers,'classify',side_effect=lambda d:d.assign(best=True,likely=False)):
            pairs = vc.extend_pairs(t,{},base,{},deep)
        self.assertEqual(pairs[['outer','inner']].values.tolist(),[[0,1],[2,3]])


"""Short reassignment chains on a planar hexagonal tessellation."""
import unittest
import numpy as np

from test_nucleus_assignment import honeycomb, nuclei_at_centers
from organograph.segmentation.nucleus_cascades import (
    Move, PatchIndex, _select_disjoint, scan_cascades, select_cascades)


class TestCascades(unittest.TestCase):
    def setUp(self):
        self.net = honeycomb()
        self.index = PatchIndex(self.net)
        nuclei, correction = nuclei_at_centers(self.net)
        assigned = nuclei['cell_id'].copy()
        points = correction['original_xyz'].copy()
        self.mid, self.extra = [np.flatnonzero(assigned == c)[0] for c in (36, 37)]
        # Consecutive patches 34, 35, 36, 37 have centers at x = 6, 12, 18, 24.
        points[self.mid,0] = 20.4
        points[self.extra,0] = 14.2
        assigned[self.extra] = -1
        self.before = dict(assigned=assigned, positions=points,
                           method=np.full(len(points),'ordinary',dtype='<U32'))
        self.deep = np.zeros(len(points),bool)

    def scan(self, locked=()):
        return scan_cascades(self.net,self.index,self.before,self.deep,locked)

    def test_move_two_without_changing_originals(self):
        original = {k:v.copy() for k,v in self.before.items()}
        polygons = self.net.cells.copy()
        scan = self.scan()
        self.assertEqual(scan['audit'].iloc[0].second_sources,1)
        self.assertFalse(select_cascades(scan, .8)['selected'])
        result = select_cascades(scan, 1.)
        self.assertEqual(len(result['selected']),1)
        after = result['after']
        self.assertEqual(after['assigned'][self.extra],36)
        self.assertEqual(after['assigned'][self.mid],37)
        np.testing.assert_array_equal(self.index.locate(after['positions'])[0],after['assigned'])
        for key in original:
            np.testing.assert_array_equal(original[key],self.before[key])
        self.assertEqual(self.net.cells,polygons)

    def test_one_edge_allowed_three_excluded(self):
        self.before['positions'][self.extra,0] = 20.
        result = select_cascades(self.scan())
        self.assertEqual(result['after']['assigned'][self.extra],37)
        self.assertEqual(result['after']['assigned'][self.mid],36)
        self.before['positions'][self.extra,0] = 7.
        self.assertFalse(select_cascades(self.scan(),100.)['selected'])

    def test_default_five_um_per_nucleus(self):
        points = self.before['positions']
        # Each step is 4.1 µm. Their sum is allowed to exceed the limit.
        points[[self.extra,self.mid],0] = [11.,17.]
        scan = self.scan()
        self.assertFalse(select_cascades(scan,3.)['selected'])
        self.assertEqual(len(select_cascades(scan)['selected']),1)
        for x in ([10.09,17.],[11.,16.09]):
            points[[self.extra,self.mid],0] = x
            self.assertFalse(select_cascades(self.scan())['selected'])

    def test_safe_middle_and_deep_extra_are_protected(self):
        self.assertFalse(select_cascades(self.scan([36]))['selected'])
        self.deep[self.extra] = True
        self.assertFalse(select_cascades(self.scan())['selected'])

    def test_deep_only_destination_opt_in_never_moves_deep_nucleus(self):
        b = self.before
        b['positions'] = np.vstack([b['positions'], [24., b['positions'][self.mid,1], 0.]])
        b['assigned'] = np.append(b['assigned'],-1)
        b['method'] = np.append(b['method'],'unassigned')
        self.deep = np.append(self.deep,True)
        scan = self.scan()
        self.assertFalse(select_cascades(scan)['selected'])
        result = select_cascades(scan,include_deep_only=True)
        self.assertEqual(len(result['selected']),1)
        self.assertEqual(result['after']['assigned'][-1],-1)
        np.testing.assert_array_equal(result['after']['positions'][-1],b['positions'][-1])

    def test_competing_routes_selected_jointly(self):
        def direct(row, target, distance):
            return (Move(row,0,target,None,distance),)
        # The shortest option alone blocks both other matches.
        routes = [direct(1,10,.1),direct(1,11,1.),direct(2,10,2.)]
        self.assertEqual(_select_disjoint(routes,[0,1,2]),[1,2])
        # Two different extras cannot displace the same middle resident twice.
        routes = [(Move(1,0,9,None,1.),Move(3,9,10,None,1.)),
                  (Move(2,4,9,None,.5),Move(3,9,11,None,.4))]
        self.assertEqual(_select_disjoint(routes,[0,1]),[1])


if __name__ == '__main__':
    unittest.main()

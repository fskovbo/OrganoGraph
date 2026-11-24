import itertools
import unittest
import numpy as np
from organograph.graph.lineages import (
    assign_lineages, lineage_composition, EXCLUSIVITY_RULES, MARKERS, LINEAGES,
)


class LineageTests(unittest.TestCase):
    def test_all_patterns_match_ordered_cell_loop(self):
        values = np.array(list(itertools.product([0, 1], repeat=len(MARKERS))))
        expected = values.copy()
        for row in expected:
            for name, blockers in EXCLUSIVITY_RULES.items():
                if any(row[MARKERS.index(b)] for b in blockers):
                    row[MARKERS.index(name)] = 0
        labels, actual = assign_lineages(values, MARKERS)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue((actual.sum(1) <= 1).all())
        self.assertEqual(labels[0], LINEAGES.index('unassigned'))
        composition = lineage_composition(labels)
        self.assertAlmostEqual(sum(composition[f'fraction_{n}'] for n in LINEAGES), 1.)

    def test_order_changes_mutual_exclusion_result(self):
        values = np.array([[name in ('Chroma', 'Lysozyme') for name in MARKERS]])
        labels, _ = assign_lineages(values, MARKERS)
        # Chroma is removed first; Lysozyme survives because Chroma is now absent.
        self.assertEqual(LINEAGES[labels[0]], 'Lysozyme')

    def test_panels_agree_and_nonshared_markers_cannot_suppress(self):
        common = [n for n in MARKERS if n != 'KI67']
        old_names = common + ['Cyclin A', 'Cyclin D', 'Mucin 2', 'Glucagon']
        new_names = common + ['KI67']
        old = np.zeros((4, len(old_names)), int)
        new = np.zeros((4, len(new_names)), int)
        old[0, old_names.index('Cyclin A')] = 1
        old[1, old_names.index('Cyclin D')] = 1
        new[:2, -1] = 1
        old[2, old_names.index('LGR5')] = new[2, new_names.index('LGR5')] = 1
        old[2, old_names.index('Mucin 2')] = 1
        np.testing.assert_array_equal(assign_lineages(old, old_names)[0], assign_lineages(new, new_names)[0])
        self.assertTrue(np.isnan(lineage_composition([])['fraction_unassigned']))

    def test_missing_or_nonbinary_is_an_error(self):
        with self.assertRaises(ValueError): assign_lineages(np.zeros((2, 6)), MARKERS[:-1])
        with self.assertRaises(ValueError): assign_lineages(np.full((2, 7), np.nan), MARKERS)

    def test_projected_membership_counts_cells_not_vertices(self):
        from organograph.crypt_morphology.conditions import projected_membership
        member = projected_membership([2, 2, 5, 7], [2, 5], 8)
        np.testing.assert_array_equal(member, [True, True, True, False])
        self.assertEqual(lineage_composition(np.array([0, 1, 7, 2])[member])['n_cells'], 3)
        with self.assertRaises(ValueError): projected_membership([8], [2], 8)


if __name__ == '__main__': unittest.main()

"""Shared active cell-condition policy for export and learning consumers."""
MIN_CRYPT_CELLS = 10
COMPOSITION_MAX_S = .75
CONDITIONS_DIRECTORY = 'conditions_depth75_v1'
POLICY = 'crypt_min10_composition_bottom75_v1'


def policy_metadata():
    return dict(name=POLICY, min_crypt_cells=MIN_CRYPT_CELLS,
                composition_max_s=COMPOSITION_MAX_S, count_population='whole original HKS crypt',
                composition_population='Original HKS crypt cells with projected depth s <= 0.75',
                coordinate='Opening-normal projected depth; s=0 deep, s=1 opening',
                variants='Conditions frozen on the baseline crypt',
                empty_composition='Excluded; no imputation')

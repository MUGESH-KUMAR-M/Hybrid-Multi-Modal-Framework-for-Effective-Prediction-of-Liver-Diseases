"""Track E guard-rails: post-treatment information never leaks into model inputs."""
from src.hcc import registry


def test_inputs_and_forbidden_columns_are_disjoint():
    inputs = set(registry.WAW_INPUTS_CLINICAL)
    assert not inputs & set(registry.WAW_FORBIDDEN_AS_INPUT)
    for t, e in registry.WAW_OUTCOMES.values():
        assert t not in inputs and e not in inputs


def test_datasets_are_open_and_have_roles():
    assert set(registry.DATASETS) == {"waw_tace", "hcc_tace_seg"}
    for d in registry.DATASETS.values():
        assert d.licence.startswith("CC BY 4.0") and d.landing_page.startswith("https://doi.org/")
    assert registry.DATASETS["hcc_tace_seg"].role.startswith("external test")

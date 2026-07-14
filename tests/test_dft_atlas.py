from adaptive_scf.dft_atlas import (
    ATLAS_POLICIES,
    atlas_scale_report,
    generate_dft_difficulty_atlas,
    make_transfer_split_manifest,
)


def test_dft_difficulty_atlas_is_large_and_chemically_diverse():
    molecules = list(generate_dft_difficulty_atlas())
    report = atlas_scale_report(molecules)
    assert report["manifest_records"] >= 2000
    assert report["planned_scf_calculations"] >= 10000
    assert {"lda", "pbe", "b3lyp", "pbe0", "r2scan"} <= set(report["functionals"])
    assert {"def2-svp", "def2-tzvp"} <= set(report["basis_sets"])
    assert "open_shell" in report["transfer_domains"]
    assert report["policies"] == list(ATLAS_POLICIES)


def test_transfer_split_manifest_contains_domain_functional_and_basis_tests():
    molecules = list(generate_dft_difficulty_atlas())
    manifest = make_transfer_split_manifest(molecules)
    assert manifest["primary_split"]["train"]
    assert manifest["primary_split"]["test"]
    assert "closed_shell_to_open_shell" in manifest["transfer_tests"]
    assert "semilocal_to_hybrid" in manifest["functional_transfer_tests"]
    assert "def2_svp_to_def2_tzvp" in manifest["basis_transfer_tests"]

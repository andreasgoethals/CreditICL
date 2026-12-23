import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import private_data
from src.data.dataset_registry import canonical_slug, display_name, is_proprietary, paper_id
from src.eval.feature_policy import prediction_features
from src.eval.ood import is_credit_like
from src.utils.check_publication import _decode, findings
from src.visualize.data_plots import correlation_pages, summary_table


@pytest.fixture
def restricted_site(tmp_path, monkeypatch):
    path = tmp_path / "site.py"
    slugs = {alias: f"{index:04}.restricted_source_{index}"
             for index, alias in enumerate(sorted(private_data.PRIVATE_KEYS), 1)}
    path.write_text(f"LEGACY_SLUGS = {slugs!r}\n", encoding="utf-8")
    monkeypatch.setenv("CREDITICL_PRIVATE_DATA", str(path))
    return slugs


def test_legacy_storage_and_ood_exclusion(restricted_site):
    legacy = restricted_site["PropLGD5"]
    assert display_name(legacy) == "PropLGD5"
    assert is_proprietary(legacy)
    assert private_data.storage_keys("lgd", "PropLGD5") == ("PropLGD5", legacy)
    assert is_credit_like(legacy.split(".", 1)[1])
    assert display_name("0001.gmsc") == "GMSC"


@pytest.mark.parametrize(("old", "slug", "label", "pid"), [
    ("PropPD1", "0009.bank_status", "Bank Loan Status", "PD13"),
    ("PropPD2", "0011.loan_default", "Imperial College Loan Default", "PD14"),
])
def test_former_pd_aliases_resolve_without_site_configuration(monkeypatch, tmp_path, old, slug, label, pid):
    monkeypatch.setattr(private_data, "_DEFAULT", tmp_path / "absent.py")
    monkeypatch.delenv("CREDITICL_PRIVATE_DATA", raising=False)
    assert canonical_slug(old) == slug
    assert display_name(old) == label
    assert paper_id(old) == pid
    assert not is_proprietary(old)
    assert private_data.storage_keys("pd", old) == (slug,)
    assert not list(findings(slug, [], []))


def test_site_file_with_old_pd_entries_keeps_lgd_private(tmp_path, monkeypatch, restricted_site):
    slugs = {**restricted_site, "PropPD1": "0009.bank_status", "PropPD2": "0011.loan_default"}
    path = tmp_path / "old-site.py"
    path.write_text(f"LEGACY_SLUGS = {slugs!r}\n", encoding="utf-8")
    monkeypatch.setenv("CREDITICL_PRIVATE_DATA", str(path))
    assert restricted_site == private_data.site(required=True).LEGACY_SLUGS
    assert private_data.publication_text("0009.bank_status") == "0009.bank_status"
    assert private_data.publication_text(restricted_site["PropLGD1"]) == "PropLGD1"


def test_public_bank_loan_status_keeps_the_exclusion_and_cat_remapping():
    selected, cats, report = prediction_features(
        "pd", "0009.bank_status", np.ones((2, 2)), [1], ["Current Loan Amount", "Term"],
    )
    assert selected.shape == (2, 1)
    assert cats == [0]
    assert report["n_features_excluded"] == 1


def test_publication_dimensions_and_correlations_exclude_restricted_source(restricted_site):
    legacy = restricted_site["PropLGD1"]
    sample = SimpleNamespace(y=np.array([0, 1]), X=np.ones((2, 2)), n_rows=2,
                             n_features=2, cat_indices=[1])
    datasets = {legacy: sample, "0001.gmsc": sample}
    table = summary_table(datasets, "lgd").set_index("dataset")
    assert table.loc["PropLGD1", ["rows", "features", "categorical"]].isna().all()
    assert table.loc["GMSC", "rows"] == 2
    assert correlation_pages(datasets, per_page=1) == 1


def test_publication_check_reads_saved_outputs_and_does_not_report_secrets(restricted_site):
    legacy = restricted_site["PropLGD5"]
    notebook = {"cells": [{"source": ["PropLGD5"], "outputs": [
        {"text": [f"{legacy} raw_private_amount", "PropLGD5: 12,345 rows"]},
        {"data": {"image/png": "raw_private_amount"}},
    ]}]}
    content = _decode("saved.ipynb", json.dumps(notebook).encode())
    assert [kind for _, kind in findings(content, ["raw_private_amount"], [12345])] == [
        "source identifier", "restricted column", "restricted row count",
    ]
    assert not list(findings("raw_private_amount.public_component", ["raw_private_amount"], []))


def test_publication_allows_inline_png_but_rejects_attachments_and_other_media():
    import base64
    import io

    from PIL import Image

    from src.utils.check_publication import _valid_notebook_media

    stream = io.BytesIO()
    Image.new("RGB", (4, 4)).save(stream, "PNG")
    png = base64.b64encode(stream.getvalue()).decode()
    data = {"image/png": [png], "text/plain": "figure"}
    cell = {"cell_type": "code", "outputs": [{"output_type": "display_data", "data": data}]}
    assert _valid_notebook_media([cell])
    data["text/html"] = "<table><tr><td>12</td></tr></table>"
    assert _valid_notebook_media([cell])
    data["text/html"] = '<img src="local.png">'
    assert not _valid_notebook_media([cell])
    del data["text/html"]
    assert not _valid_notebook_media([{**cell, "attachments": {"file": data}}])
    assert not _valid_notebook_media([{**cell, "cell_type": "markdown"}])
    for mime, value in (("image/png", "invalid"), ("image/svg+xml", "svg"), ("application/pdf", png)):
        assert not _valid_notebook_media([{"cell_type": "code", "outputs": [
            {"output_type": "display_data", "data": {mime: value}}
        ]}])


def test_explicit_missing_configuration_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("CREDITICL_PRIVATE_DATA", str(tmp_path / "missing.py"))
    with pytest.raises(FileNotFoundError, match="local dataset configuration"):
        private_data.site()

import pytest

from bitsandbytes.cextension import HIP_ENVIRONMENT, get_cuda_bnb_library_path
from bitsandbytes.cuda_specs import CUDASpecs


@pytest.fixture
def cuda120_spec() -> CUDASpecs:
    return CUDASpecs(
        cuda_version_string="120",
        highest_compute_capability=(8, 6),
        cuda_version_tuple=(12, 0),
    )


@pytest.mark.skipif(HIP_ENVIRONMENT, reason="this test is not supported on ROCm")
def test_get_cuda_bnb_library_path(monkeypatch, cuda120_spec):
    monkeypatch.delenv("BNB_CUDA_VERSION", raising=False)
    assert get_cuda_bnb_library_path(cuda120_spec).stem == "libbitsandbytes_cuda120"


@pytest.mark.skipif(HIP_ENVIRONMENT, reason="this test is not supported on ROCm")
def test_get_cuda_bnb_library_path_override(monkeypatch, cuda120_spec, caplog):
    monkeypatch.setenv("BNB_CUDA_VERSION", "110")
    assert get_cuda_bnb_library_path(cuda120_spec).stem == "libbitsandbytes_cuda110"
    assert "BNB_CUDA_VERSION" in caplog.text  # did we get the warning?


@pytest.mark.parametrize(
    ("hip_version", "expected"),
    [
        ("7.17.26422", "717"),
        ("10.2.0", "102"),
        ("7.2.0", "72"),
    ],
)
def test_get_rocm_version_string_preserves_minor_digits(monkeypatch, hip_version, expected):
    import torch

    from bitsandbytes.cuda_specs import get_cuda_version_string, get_cuda_version_tuple

    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", hip_version)
    get_cuda_version_tuple.cache_clear()
    try:
        assert get_cuda_version_string() == expected
    finally:
        get_cuda_version_tuple.cache_clear()


def test_get_cuda_version_string_keeps_cuda_suffix_convention(monkeypatch):
    import torch

    from bitsandbytes.cuda_specs import get_cuda_version_string, get_cuda_version_tuple

    monkeypatch.setattr(torch.version, "cuda", "12.1")
    monkeypatch.setattr(torch.version, "hip", None)
    get_cuda_version_tuple.cache_clear()
    try:
        assert get_cuda_version_string() == "121"
    finally:
        get_cuda_version_tuple.cache_clear()

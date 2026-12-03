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


@pytest.fixture
def rocm87_spec() -> CUDASpecs:
    return CUDASpecs(
        cuda_version_string="87",
        highest_compute_capability=(0, 0),
        cuda_version_tuple=(8, 7),
    )


@pytest.mark.skipif(not HIP_ENVIRONMENT, reason="this test is only supported on ROCm")
def test_get_rocm_bnb_library_path_uses_system_hipconfig(monkeypatch, tmp_path, rocm87_spec):
    from types import SimpleNamespace

    import bitsandbytes.cextension as cextension

    monkeypatch.setattr(cextension, "PACKAGE_DIR", tmp_path)
    monkeypatch.delenv("BNB_ROCM_VERSION", raising=False)
    monkeypatch.delenv("BNB_CUDA_VERSION", raising=False)
    (tmp_path / "libbitsandbytes_rocm102.so").touch()
    monkeypatch.setattr(
        cextension.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="10.2.0\n"),
    )

    assert get_cuda_bnb_library_path(rocm87_spec).name == "libbitsandbytes_rocm102.so"


@pytest.mark.skipif(not HIP_ENVIRONMENT, reason="this test is only supported on ROCm")
def test_get_rocm_bnb_library_path_explicit_override(monkeypatch, tmp_path, rocm87_spec):
    import bitsandbytes.cextension as cextension

    monkeypatch.setattr(cextension, "PACKAGE_DIR", tmp_path)
    monkeypatch.setenv("BNB_ROCM_VERSION", "10.2")
    monkeypatch.delenv("BNB_CUDA_VERSION", raising=False)

    assert get_cuda_bnb_library_path(rocm87_spec).name == "libbitsandbytes_rocm102.so"

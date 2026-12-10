""" JAX engine for SQC + world-model explore. The PyTorch code is the
    reference and must not change behaviour; everything here is validated
    against it by the checks in jax_engine/checks/ (see JAX_PORT_REPORT.md).

    JAX lives in its own virtual environment (/workspace/jax_venv on the
    pod): jax[cuda12] wheels have replaced torch's CUDA libraries before.
"""

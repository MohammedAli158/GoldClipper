# Phase 25: Docker (GPU, optional)

LangChain: not applicable (GPU container only).

Files: Dockerfile.gpu, docker-compose.gpu.yml.

Spec: NVIDIA CUDA base image, same app install, compose override requesting GPU access. Keep it minimal; document it as optional. If you cannot test it (no GPU), say so explicitly instead of claiming it works.

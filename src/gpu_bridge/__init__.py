"""GPU Bridge: runs GPU workloads (Blender, GPT-SoVITS) on interchangeable compute backends.

Clients (REST, MCP, CLI) -> Bridge (jobs, artifacts) -> Workload -> Backend -> GPU runtime.
See docs/GPU_BRIDGE.md.
"""

__version__ = "0.1.0"

"""
comfyui-lora-helpers
====================
Helper nodes for evaluating and managing LoRA models inside ComfyUI.

Adding a new node
-----------------
1. Create nodes/your_node.py and define YOUR_CLASS_MAPPINGS / YOUR_NAME_MAPPINGS.
2. Import them here and merge into NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS.
"""

from .nodes.klein_lora_xy_sampler import KLEIN_LORA_XY_CLASS_MAPPINGS, KLEIN_LORA_XY_NAME_MAPPINGS
from .nodes.xy_grid_assembler import XY_GRID_CLASS_MAPPINGS, XY_GRID_NAME_MAPPINGS

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

NODE_CLASS_MAPPINGS.update(KLEIN_LORA_XY_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(KLEIN_LORA_XY_NAME_MAPPINGS)

NODE_CLASS_MAPPINGS.update(XY_GRID_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(XY_GRID_NAME_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

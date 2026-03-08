"""
╔══════════════════════════════════════════════════════════════╗
║           BLENDER AI AGENT — Powered by Local Ollama         ║
║   Auto-generates, runs, corrects and refines Blender code    ║
╚══════════════════════════════════════════════════════════════╝
HOW TO USE:
1. Open Blender
2. Go to Scripting tab
3. Click "New"
4. Paste this entire script
5. Click "Run Script"
6. A panel appears in N sidebar (press N)
7. Select your model from dropdown
8. Type your prompt and click Generate!

REQUIREMENTS:
- Ollama running: ollama serve
- Any Ollama model (tested with qwen2.5, deepseek, codellama)
- Blender 3.x or 4.x
"""
import bpy
from .core import BlenderAIAgentProperties
from .operators import (
    BLENDERAI_OT_RefreshModels,
    BLENDERAI_OT_Generate,
    BLENDERAI_OT_Refine,
    BLENDERAI_OT_HistoryPrev,
    BLENDERAI_OT_HistoryNext,
    BLENDERAI_OT_ViewCode,
    BLENDERAI_OT_ClearScene,
    BLENDERAI_OT_SetPrompt,
    BLENDERAI_OT_QuickRender,
    BLENDERAI_OT_SaveRender,
    BLENDERAI_OT_ExportCode,
    BLENDERAI_OT_CancelGeneration,
    BLENDERAI_OT_UseCustomPrompt,
    BLENDERAI_OT_CopyError
)
from .ui import BLENDERAI_PT_Panel



# =============================================
# REGISTER
# =============================================
classes = [
    BlenderAIAgentProperties,
    BLENDERAI_OT_RefreshModels,
    BLENDERAI_OT_Generate,
    BLENDERAI_OT_Refine,
    BLENDERAI_OT_HistoryPrev,
    BLENDERAI_OT_HistoryNext,
    BLENDERAI_OT_ViewCode,
    BLENDERAI_OT_ClearScene,
    BLENDERAI_OT_SetPrompt,
    BLENDERAI_OT_QuickRender,
    BLENDERAI_OT_SaveRender,
    BLENDERAI_OT_ExportCode,
    BLENDERAI_OT_CancelGeneration,
    BLENDERAI_OT_UseCustomPrompt,
    BLENDERAI_OT_CopyError,
    BLENDERAI_PT_Panel,
]


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.blender_ai_props = bpy.props.PointerProperty(
        type=BlenderAIAgentProperties
    )
    print("\n" + "=" * 60)
    print("✅ DYNAMIC Blender AI Agent loaded!")
    print("=" * 60)
    print("📍 Press N in 3D viewport → AI Agent tab")
    print("📍 Select your model from dropdown")
    print("📍 Adjust temperature for creativity")
    print("📍 Click Refresh to update model list")
    print("=" * 60 + "\n")


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.blender_ai_props
    print("👋 Blender AI Agent unregistered")


if __name__ == "__main__":
    register()
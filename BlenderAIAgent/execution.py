import bpy
import re
import time
import threading
import traceback
import builtins
from .core import state, ask_ai, extract_code
from .prompts import CORRECTION_SYSTEM_PROMPT, _COMMON_BLENDER_MISTAKES



# =============================================
# BACKGROUND WORKER — NETWORK ONLY, NO bpy CALLS
# =============================================
# CRITICAL: Blender's bpy API is NOT thread-safe.
# The background thread must NEVER call bpy.ops, bpy.data, exec(), etc.
# Its only job: talk to Ollama over HTTP and store the raw code string.
# All bpy execution happens in the modal callback on the main thread.

def _fetch_code_from_ollama(prompt: str, system: str, model: str,
                             temperature: float, max_tokens: int):
    """
    Background thread entry point.
    Calls Ollama, extracts the code string, stores it in state.
    Does NOT touch bpy in any way.
    """
    global state
    try:
        state.status = f"🤖 {model} is writing..."
        response = ask_ai(prompt, system, model=model,
                              temperature=temperature, max_tokens=max_tokens)

        print(f"\n🔍 {model} RESPONSE (first 800 chars):")
        print("=" * 50)
        print(response[:800])
        print("=" * 50)

        code = extract_code(response)
        if not code:
            state.error = "AI returned empty response"
            state.code = ""
        else:
            state.code = code
            state.error = ""

    except Exception as e:
        state.error = str(e)
        state.code = ""
        print(f"❌ Ollama error: {e}")
    finally:
        state.done = True



def _fetch_correction_from_ollama(code: str, error_msg: str, model: str) -> str:
    """
    Background thread: ask Ollama to fix broken code.
    Sends the EXACT error traceback and common Blender API pitfalls.
    Returns the corrected code string (or the original on failure).
    Does NOT touch bpy.
    """
    # Extract just the most useful part of the traceback (last 30 lines)
    error_lines = error_msg.strip().splitlines()
    short_error = "\n".join(error_lines[-30:]) if len(error_lines) > 30 else error_msg

    fix_prompt = (
        f"The following Blender Python script failed with this EXACT error:\n\n"
        f"ERROR TRACEBACK:\n{short_error}\n\n"
        f"{_COMMON_BLENDER_MISTAKES}\n"
        f"BROKEN CODE:\n{code}\n\n"
        f"Study the error carefully. Fix ONLY what the error points to.\n"
        f"Output ONLY the complete corrected Python code:"
    )
    try:
        response = ask_ai(fix_prompt, CORRECTION_SYSTEM_PROMPT,
                              model=model, temperature=0.05)  # very low temp for precise fixes
        fixed = extract_code(response)
        return fixed if fixed else code
    except Exception:
        return code
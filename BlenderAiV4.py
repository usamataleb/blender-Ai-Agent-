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
import ast
import json
import urllib.request
import urllib.error
import traceback
import re
import threading
import subprocess
import builtins
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List
import time

# =============================================
# CONFIGURATION
# =============================================
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
MAX_RETRIES = 3

OLLAMA_URLS_TO_TRY = [
    "http://localhost:11434/api/generate",
    "http://127.0.0.1:11434/api/generate",
    "http://localhost:11435/api/generate",
    "http://127.0.0.1:11435/api/generate",
]

# Safe imports that AI-generated Blender code is allowed to use
ALLOWED_IMPORTS = {'bpy', 'bmesh', 'math', 'mathutils', 'random', 'colorsys', 'numpy'}

# =============================================
# CENTRALISED STATE
# =============================================
@dataclass
class AgentState:
    thread: object = None
    code: str = ""
    error: str = ""
    done: bool = False
    busy: bool = False          # True while a modal operator is running
    status: str = ""
    start_time: float = 0.0    # time.time() when generation started
    elapsed: float = 0.0       # seconds taken for last generation
    # Cached network results (reset on Refresh)
    cached_url: str = ""
    cached_models: List[str] = field(default_factory=list)
    # Generation history for prev/next navigation
    history: List[str] = field(default_factory=list)
    history_index: int = -1

state = AgentState()

# =============================================
# SECURITY — AST-based code validator
# =============================================
def validate_code(code: str):
    """
    Check that code only uses allowed imports.
    SyntaxErrors are NOT blocked here — we let exec()/compile() report
    them naturally so the auto-correction loop can fix them.
    Returns (ok: bool, msg: str | None).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Don't block — pass through so exec() gives the real error
        # and the correction loop can fix it
        return True, None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split('.')[0]
                if top not in ALLOWED_IMPORTS:
                    return False, f"Blocked import: '{alias.name}'"
        if isinstance(node, ast.ImportFrom):
            top = (node.module or "").split('.')[0]
            if top and top not in ALLOWED_IMPORTS:
                return False, f"Blocked import: 'from {node.module}'"

    return True, None

# =============================================
# OLLAMA MODEL DETECTION
# =============================================
def get_ollama_models() -> List[str]:
    """Fetch available models from Ollama, with CLI and hardcoded fallbacks."""
    # Return cached list if already populated
    if state.cached_models:
        return state.cached_models

    # 1. Try REST API
    try:
        req = urllib.request.Request(OLLAMA_TAGS_URL)
        with urllib.request.urlopen(req, timeout=3) as response:
            result = json.loads(response.read().decode('utf-8'))
            models = [m["name"] for m in result.get("models", [])]
            if models:
                state.cached_models = models
                print(f"✅ Found Ollama models (API): {', '.join(models)}")
                return models
    except Exception as e:
        print(f"⚠️ API model fetch failed: {e}")

    # 2. Try CLI
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')[1:]
            models = [line.split()[0] for line in lines if line.strip()]
            if models:
                state.cached_models = models
                print(f"✅ Found Ollama models (CLI): {', '.join(models)}")
                return models
    except Exception:
        pass

    # 3. Hardcoded fallback
    print("⚠️ Using fallback model list")
    fallback = [
        "qwen2.5:7b", "deepseek-r1:7b", "codellama:7b",
        "llama3.2:3b", "mistral:7b", "phi3:mini",
    ]
    state.cached_models = fallback
    return fallback


def find_ollama_url() -> Optional[str]:
    """
    Auto-detect the URL Ollama is running on.
    Result is cached in AgentState so we only probe once per session.
    """
    if state.cached_url:
        return state.cached_url

    for url in OLLAMA_URLS_TO_TRY:
        try:
            test_url = url.replace("/api/generate", "")
            req = urllib.request.Request(test_url)
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    state.cached_url = url
                    print(f"✅ Found Ollama at: {url}")
                    return url
        except Exception:
            continue

    return None

# =============================================
# PROPERTIES
# =============================================
def _model_items(self, context):
    """EnumProperty items callback — uses cached list, never hits network on every redraw."""
    return [(m, m, f"Use {m} for generation") for m in get_ollama_models()]


class BlenderAIAgentProperties(bpy.types.PropertyGroup):
    api_provider: bpy.props.EnumProperty(
        name="API Provider",
        description="Choose between local Ollama or an Online OpenAI-compatible API",
        items=[
            ('OLLAMA', 'Local (Ollama)', 'Use local Ollama models'),
            ('OPENAI', 'Online (OpenAI API)', 'Use an online OpenAI-compatible API'),
            ('ANTHROPIC', 'Online (Anthropic API)', 'Directly use Anthropic Claude models'),
        ],
        default='OLLAMA',
    )
    online_api_url: bpy.props.StringProperty(
        name="API URL",
        description="The endpoint URL for the OpenAI compatible API",
        default="https://api.openai.com/v1/chat/completions",
    )
    online_api_key: bpy.props.StringProperty(
        name="API Key",
        description="Your API key for the online service",
        subtype='PASSWORD',
        default="",
    )
    online_model: bpy.props.StringProperty(
        name="Model Name",
        description="The name of the online model to use (e.g. gpt-4o, claude-3-5-sonnet-20240620)",
        default="gpt-4o",
    )

    prompt: bpy.props.StringProperty(
        name="Prompt",
        description="Describe what you want to create or animate",
        default="Create a flying bajaj tuk tuk with neon cyan lights",
        maxlen=1000,
    )
    model: bpy.props.EnumProperty(
        name="Model",
        description="Select Ollama model to use",
        items=_model_items,
    )
    status: bpy.props.StringProperty(
        name="Status",
        default="Ready — Enter your prompt and click Generate!",
    )
    generated_code: bpy.props.StringProperty(name="Generated Code", default="")
    retry_count: bpy.props.IntProperty(default=0)
    refine_prompt: bpy.props.StringProperty(
        name="Refine",
        description="Describe what to change or fix",
        default="",
        maxlen=500,
    )
    temperature: bpy.props.FloatProperty(
        name="Temperature",
        description="Creativity (0.0 = precise, 1.0 = creative)",
        default=0.2, min=0.0, max=1.0, subtype='FACTOR',
    )
    max_tokens: bpy.props.IntProperty(
        name="Max Tokens",
        description="Maximum response length",
        default=4096, min=512, max=8192,
    )
    # Style preset
    style_preset: bpy.props.EnumProperty(
        name="Style",
        description="Visual style preset injected into the prompt",
        items=[
            ('NONE',        'None',            'No style override'),
            ('REALISTIC',   'Realistic',       'Photorealistic PBR materials and studio lighting'),
            ('CYBERPUNK',   'Cyberpunk',       'Neon lights, dark atmosphere, glowing emissive materials'),
            ('LOWPOLY',     'Low Poly',        'Flat shaded, minimal geometry, pastel colors'),
            ('CARTOON',     'Cartoon',         'Bright solid colors, thick outlines, exaggerated shapes'),
            ('SCIFI',       'Sci-Fi',          'Metallic surfaces, glowing panels, futuristic design'),
            ('NATURE',      'Nature',          'Organic shapes, earth tones, moss/wood textures'),
            ('PRODUCT',     'Product Viz',     'White studio background, soft shadows, chrome/matte materials'),
        ],
        default='NONE',
    )
    # Render engine choice
    render_engine: bpy.props.EnumProperty(
        name="Renderer",
        items=[
            ('CYCLES',   'Cycles',   'Path-traced photorealism (slower)'),
            ('BLENDER_EEVEE', 'EEVEE', 'Real-time rasterisation (faster)'),
        ],
        default='BLENDER_EEVEE',
    )
    # Generation stats (read-only display)
    last_elapsed: bpy.props.StringProperty(default="")
    # Custom quick prompt slots
    custom_prompt_1: bpy.props.StringProperty(name="", default="", maxlen=200)
    custom_prompt_2: bpy.props.StringProperty(name="", default="", maxlen=200)
    custom_prompt_3: bpy.props.StringProperty(name="", default="", maxlen=200)
    show_custom_prompts: bpy.props.BoolProperty(name="Custom Prompts", default=False)
    show_settings: bpy.props.BoolProperty(name="Advanced Settings", default=False)
    # Full error text for the Copy Error button (no length limit)
    last_error: bpy.props.StringProperty(name="Last Error", default="")

# =============================================
# API REQUEST HANDLING
# =============================================
def ask_ai(prompt, system_prompt="", model=None, temperature=0.2, max_tokens=4096) -> str:
    """Send a prompt to either local Ollama or an Online API returning the text response."""
    props = bpy.context.scene.blender_ai_props
    provider = props.api_provider

    if provider == 'OLLAMA':
        working_url = find_ollama_url()
        if not working_url:
            raise urllib.error.URLError("Ollama not found on any port! Is Ollama running?")

        if not model:
            try:
                model = props.model
            except Exception:
                model = "qwen2.5:7b"

        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        payload = json.dumps({
            "model": model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }).encode('utf-8')

        req = urllib.request.Request(
            working_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result.get("response", "")
            
    elif provider == 'OPENAI':
        api_url = props.online_api_url
        if not api_url:
            raise ValueError("Online API URL is not configured.")
            
        api_key = props.online_api_key
        if not model:
            model = props.online_model or "gpt-4o"
            
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode('utf-8')
        
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
            
        req = urllib.request.Request(
            api_url,
            data=payload,
            headers=headers,
            method="POST",
        )
        
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.loads(response.read().decode('utf-8'))
            choices = result.get("choices", [])
            if not choices:
                return ""
            return choices[0].get("message", {}).get("content", "")

    elif provider == 'ANTHROPIC':
        api_url = props.online_api_url
        if not api_url or api_url == "https://api.openai.com/v1/chat/completions":
            api_url = "https://api.anthropic.com/v1/messages"
            
        api_key = props.online_api_key
        if not model:
            model = props.online_model or "claude-3-5-sonnet-20240620"
            
        payload_dict = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}]
        }
        if system_prompt:
            payload_dict["system"] = system_prompt
            
        payload = json.dumps(payload_dict).encode('utf-8')
        
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": api_key,
        }
            
        req = urllib.request.Request(
            api_url,
            data=payload,
            headers=headers,
            method="POST",
        )
        
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.loads(response.read().decode('utf-8'))
            content = result.get("content", [])
            if not content:
                return ""
            return content[0].get("text", "")

    return ""


def extract_code(response_text: str) -> str:
    """
    Extract Python code from an AI response.
    Tries fenced code blocks first, then a conservative line-by-line scan.
    """
    # Remove reasoning model thought blocks (e.g. Deepseek-R1)
    response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL)

    # 1. Fenced code blocks
    for pattern in [r'```python\n(.*?)```', r'```\n(.*?)```', r'```(.*?)```']:
        matches = re.findall(pattern, response_text, re.DOTALL)
        if matches:
            return matches[0].strip()

    # 2. Heuristic line scan — only start collecting on a real Python statement,
    #    NOT on a bare comment line (avoids pulling in prose explanations).
    CODE_STARTERS = (
        'import bpy', 'from bpy', 'import math',
        'bpy.', 'def ', 'class ',
    )
    lines = response_text.split('\n')
    code_lines = []
    in_code = False
    for line in lines:
        stripped = line.strip()
        if any(stripped.startswith(x) for x in CODE_STARTERS):
            in_code = True
        if in_code and not stripped.startswith(('```', '"""')):
            code_lines.append(line)

    if code_lines:
        return '\n'.join(code_lines).strip()

    # 3. Last-resort: strip fences and return everything
    return re.sub(r'```\w*\n?', '', response_text).strip()


def sanitise_code(code):
    # Fix 1: .inputs["X"].default_value = Y  ->  safe_set(node, "X", Y)
    SOCKET_RE = re.compile(
        r'(\w+)\.inputs\[(["\'][^"\']+["\'])\]\.default_value\s*=\s*([^\n#]+)'
    )
    def _rs(m):
        return "safe_set({}, {}, {})".format(
            m.group(1), m.group(2), m.group(3).strip()
        )
    code = SOCKET_RE.sub(_rs, code)

    # Fix 2: Wrong Screw axis string
    for bad, good in [("'Z_AXIS'","'Z'"),("'X_AXIS'","'X'"),("'Y_AXIS'","'Y'")]:
        code = code.replace("screw.axis = " + bad, "screw.axis = " + good)

    # Fix 3: mat.blend_method removed in Blender 4.x
    for stmt in [
        r"mat\.blend_method\s*=\s*'BLEND'",
        r'mat\.blend_method\s*=\s*"BLEND"',
        r"mat\.blend_method\s*=\s*'OPAQUE'",
        r"mat\.blend_method\s*=\s*'CLIP'",
        r"mat\.surface_render_method\s*=\s*'BLENDED'",
    ]:
        code = re.sub(
            r"^(\s*)(" + stmt + r")\s*$",
            r"\1try:\n\1    \2\n\1except Exception: pass",
            code,
            flags=re.MULTILINE
        )

    # Fix 4: modifier_apply -> apply_mod() for Blender 3.x/4.x compat
    MOD1 = re.compile(
        r"bpy\.ops\.object\.modifier_apply\s*\([^)]*modifier\s*=\s*['\"]([^'\"]+)['\"]\s*\)"
    )
    MOD2 = re.compile(
        r"bpy\.ops\.object\.modifier_apply\s*\([^)]*modifier\s*=\s*([\w\.]+\.name)\s*\)"
    )
    code = MOD1.sub(
        lambda m: "apply_mod(bpy.context.view_layer.objects.active, '{}')".format(m.group(1)),
        code,
    )
    code = MOD2.sub(
        lambda m: "apply_mod(bpy.context.view_layer.objects.active, {})".format(m.group(1)),
        code,
    )

    # Fix 5: Replace bpy.ops scene-clearing with context-free bpy.data approach
    SAFE_CLEAR = (
        "{0}# --- safe scene clear ---\n"
        "{0}for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)\n"
        "{0}for m in list(bpy.data.meshes):    bpy.data.meshes.remove(m)\n"
        "{0}for m in list(bpy.data.materials): bpy.data.materials.remove(m)\n"
        "{0}for c in list(bpy.data.curves):    bpy.data.curves.remove(c)\n"
        "{0}for l in list(bpy.data.lights):    bpy.data.lights.remove(l)\n"
        "{0}for ca in list(bpy.data.cameras):  bpy.data.cameras.remove(ca)\n"
        "{0}# --- end safe scene clear ---"
    )
    SEL_DEL = re.compile(
        r"([ \t]*)bpy\.ops\.object\.select_all\s*\(action\s*=\s*['\"]SELECT['\"]\)"
        r"\s*\n?[ \t]*bpy\.ops\.object\.delete\s*\([^)]*\)"
    )
    DEL = re.compile(
        r"([ \t]*)bpy\.ops\.object\.delete\s*\(\s*(?:use_global\s*=\s*(?:True|False))?\s*\)"
    )
    code = SEL_DEL.sub(lambda m: SAFE_CLEAR.format(m.group(1)), code)
    code = DEL.sub(
        lambda m: m.group(1) + "for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)",
        code,
    )

    # Fix 5b: Deepseek hallucinates bpy.ops.scene.clear() / bpy.ops.scene.new() — neither exists
    code = re.sub(
        r"^([ \t]*)bpy\.ops\.scene\.(?:clear|new|reset|delete_all)\s*\([^)]*\)",
        lambda m: SAFE_CLEAR.format(m.group(1)),
        code,
        flags=re.MULTILINE
    )

    # Fix 6: Wrong bmesh.ops operator names — the AI commonly hallucinates these
    _BMESH_OP_FIXES = {
        # Extrude variants
        "extrude_face":          "extrude_face_region",
        "extrude_faces":         "extrude_face_region",
        "extrude_faces_indiv":   "extrude_discrete_faces",
        "extrude_edge":          "extrude_edge_only",
        "extrude_edges":         "extrude_edge_only",
        "extrude_verts":         "extrude_vert_indiv",
        "extrude_vertices":      "extrude_vert_indiv",
        # Inset
        "inset":                 "inset_faces",
        "inset_region":          "inset_faces",
        # Subdivide
        "subdivide":             "subdivide_edges",
        "subdivide_face":        "subdivide_faces",
        # Bevel
        "bevel_verts":           "bevel",
        # Translate / transform
        "translate_verts":       "translate",
        "rotate_verts":          "rotate",
        "scale_verts":           "scale",
        # Normals
        "recalc_face_normals":   "recalc_face_normals",
        "normals_make_consistent": "recalc_face_normals",
        # Misc
        "remove_doubles":        "remove_doubles",
        "delete_verts":          "delete",
        "delete_faces":          "delete",
        "delete_edges":          "delete",
        "loop_cut":              "subdivide_edges",
        "spin":                  "spin",
        "mirror":                "mirror",
        "create_box":            "create_cube",
    }
    for wrong, right in _BMESH_OP_FIXES.items():
        # Match bmesh.ops.WRONG( but not bmesh.ops.RIGHT( if already correct
        code = re.sub(
            r"bmesh\.ops\." + re.escape(wrong) + r"\s*\(",
            "bmesh.ops." + right + "(",
            code,
        )

    TRANSLATE_RE = re.compile(r"bmesh\.ops\.translate\s*\(\s*(\w+)\s*,\s*vec\s*=")
    def _fix_translate(m):
        arg = m.group(1)
        if arg == "bm":
            return "bmesh.ops.translate(bm, verts=[], vec="
        return "bmesh.ops.translate(bm, verts={}, vec=".format(arg)
    code = TRANSLATE_RE.sub(_fix_translate, code)

    # Fix 8: AI generating bm.create_box(...) instead of bmesh.ops.create_cube(bm, ...)
    code = re.sub(
        r"(?:(?:bm|bmesh)\.)create_(?:box|cube)\s*\(",
        r"bmesh.ops.create_cube(bm, ",
        code
    )

    # Fix 8: Renamed / invalid kwargs in bpy.ops.mesh.primitive_* (Blender 3.x → 4.x)
    # The most common: diameter= was renamed to radius= across all primitives
    # Also: size= still works for cube, but many AI models use wrong names
    _PRIM_KWARG_FIXES = [
        # UV Sphere: diameter → radius
        (re.compile(r"(primitive_uv_sphere_add\s*\([^)]*)\bdiameter\s*=\s*([^,)]+)"),
         lambda m: m.group(1) + "radius=" + m.group(2)),
        # ICO Sphere: diameter → radius  (also subdivisions not subdivision)
        (re.compile(r"(primitive_ico_sphere_add\s*\([^)]*)\bdiameter\s*=\s*([^,)]+)"),
         lambda m: m.group(1) + "radius=" + m.group(2)),
        (re.compile(r"(primitive_ico_sphere_add\s*\([^)]*)\bsubdivision\b"),
         lambda m: m.group(1) + "subdivisions"),
        # Cylinder / Cone: depth still valid but radius1/radius2 correct; diameter → radius
        (re.compile(r"(primitive_cylinder_add\s*\([^)]*)\bdiameter\s*=\s*([^,)]+)"),
         lambda m: m.group(1) + "radius=" + m.group(2)),
        (re.compile(r"(primitive_cone_add\s*\([^)]*)\bdiameter1\s*=\s*([^,)]+)"),
         lambda m: m.group(1) + "radius1=" + m.group(2)),
        (re.compile(r"(primitive_cone_add\s*\([^)]*)\bdiameter2\s*=\s*([^,)]+)"),
         lambda m: m.group(1) + "radius2=" + m.group(2)),
        # Circle: radius valid, but diameter → radius
        (re.compile(r"(primitive_circle_add\s*\([^)]*)\bdiameter\s*=\s*([^,)]+)"),
         lambda m: m.group(1) + "radius=" + m.group(2)),
        # Torus: major/minor_radius correct; major/minor_segments correct
        # AI sometimes writes: segments= instead of major_segments=
        (re.compile(r"(primitive_torus_add\s*\([^)]*)\bsegments\s*=\s*([^,)]+)"),
         lambda m: m.group(1) + "major_segments=" + m.group(2)),
        # light_add: energy not a valid kwarg on the add call — must set obj.data.energy after
        (re.compile(r"(light_add\s*\([^)]*),\s*energy\s*=\s*[^,)]+"),
         lambda m: m.group(1)),
    ]
    for pattern, replacement in _PRIM_KWARG_FIXES:
        code = pattern.sub(replacement, code)

    # Fix 9: BMesh outdated internal index table (ensure_lookup_table)
    # The AI often does `bm.verts[i]` right after creating geometry, which throws IndexError
    code = re.sub(
        r"^([ \t]*)(.*?)(\b(\w+)\.(?:verts|edges|faces)\[.*)$",
        r"\1if hasattr(\4, 'verts') and hasattr(\4.verts, 'ensure_lookup_table'): \4.verts.ensure_lookup_table(); \4.edges.ensure_lookup_table(); \4.faces.ensure_lookup_table()\n\1\2\3",
        code,
        flags=re.MULTILINE
    )

    # Fix 9b: AI hallucinates ensure_lookup_table() on Mesh objects (which don't have it)
    code = re.sub(
        r"(\b[\w\.]+)\.ensure_lookup_table\(\)",
        r"getattr(\1, 'ensure_lookup_table', lambda: None)()",
        code
    )

    # Fix 9: bpy.ops.object.light_add energy kwarg (not valid — must be set on obj.data)
    # Replace: bpy.ops.object.light_add(type='POINT', energy=500, location=(...))
    # With:    bpy.ops.object.light_add(type='POINT', location=(...))
    #          bpy.context.active_object.data.energy = 500
    def _fix_light_energy(m):
        indent = m.group(1)
        before = m.group(2)
        energy = m.group(3)
        after = m.group(4)
        
        fixed = before + after
        fixed = re.sub(r',\s*\)', ')', fixed)
        fixed = re.sub(r'\(\s*,', '(', fixed)
        fixed = re.sub(r',\s*,', ',', fixed)
        
        # If removing energy= leaves two keywords touching (e.g. type='AREA' location=...), insert comma
        fixed = re.sub(r'([\'"\]\d\w])\s+(\w+)\s*=', r'\1, \2=', fixed)
        fixed = re.sub(r'(\))\s+(\w+)\s*=', r'\1, \2=', fixed)
        
        if fixed.count('(') > fixed.count(')'):
            fixed += ')' * (fixed.count('(') - fixed.count(')'))
        
        return f"{indent}{fixed}\n{indent}bpy.context.active_object.data.energy = {energy}"

    code = re.sub(
        r"^([ \t]*)(.*?\bbpy\.ops\.object\.light_add\b.*?),?\s*energy\s*=\s*([^,)]+),?(.*)$",
        _fix_light_energy,
        code,
        flags=re.MULTILINE
    )

    # Fix 10: bpy.ops.object.modifier_add -> obj.modifiers.new
    # The AI often calls modifier_add without proper context.
    code = re.sub(
        r"bpy\.ops\.object\.modifier_add\s*\(\s*type\s*=\s*(['\"][A-Z_]+['\"])\s*\)",
        r"bpy.context.active_object.modifiers.new(name=\1, type=\1)",
        code,
    )

    # Fix 11: AI hallucinates `bpy.data cameras` (missing dot)
    # Fix 12: AI hallucinates `scene.nodes` instead of `scene.node_tree.nodes` for Compositor
    code = re.sub(
        r"(\b(?:scene|scn|sc|bpy\.context\.scene|bpy\.data\.scenes\[[^\]]+\]))\.nodes\b",
        r"\1.node_tree.nodes",
        code
    )
    code = re.sub(
        r"(\b(?:scene|scn|sc|bpy\.context\.scene|bpy\.data\.scenes\[[^\]]+\]))\.links\b",
        r"\1.node_tree.links",
        code
    )
    # Fix 13: AI uses 'cube', 'sphere', etc. without assigning them after an add op
    def _inject_mesh_assignment(m):
        indent = m.group(1)
        full_match = m.group(0)
        prim_type = m.group(2)
        var_name = prim_type.split('_')[-1] # cube -> cube, uv_sphere -> sphere
        return f"{full_match}\n{indent}{var_name} = bpy.context.active_object\n{indent}obj = bpy.context.active_object"

    code = re.sub(
        r"^([ \t]*)bpy\.ops\.mesh\.primitive_([a-z_]+)_add\s*\([^)]*\)",
        _inject_mesh_assignment,
        code,
        flags=re.MULTILINE
    )

    def _inject_obj_assignment(m):
        indent = m.group(1)
        full_match = m.group(0)
        prim_type = m.group(2) # light, camera, etc.
        return f"{full_match}\n{indent}{prim_type} = bpy.context.active_object\n{indent}obj = bpy.context.active_object"

    code = re.sub(
        r"^([ \t]*)bpy\.ops\.object\.([a-z_]+)_add\s*\([^)]*\)",
        _inject_obj_assignment,
        code,
        flags=re.MULTILINE
    )

    # Fix 14: AI sometimes writes plain English describing what it's doing
    # in the middle of the code, causing SyntaxErrors like:
    #   "wheel meshes created using cylinders"
    # We use AST to iteratively find and comment out English-only lines.
    import ast as _ast
    _lines = code.split('\n')
    _iters = 0
    while _iters < 50:
        _iters += 1
        try:
            _ast.parse('\n'.join(_lines))
            break
        except SyntaxError as _e:
            if _e.lineno is not None:
                _err_line = _e.lineno - 1
                _bad = _lines[_err_line].strip()
                if _bad and not any(c in _bad for c in "=(.[{'\":+*/-"):
                    _lines[_err_line] = "# SILENCED HALLUCINATION: " + _lines[_err_line]
                else:
                    break
            else:
                break
    code = '\n'.join(_lines)

    # Fix 15: Universal parenthesis/bracket balancer.
    # Deepseek frequently truncates lines mid-expression, leaving unclosed (, [, or {.
    # We scan each line and append missing closers so Python can at least parse the code.
    _balanced = []
    for _line in code.split('\n'):
        _opens  = _line.count('(') - _line.count(')')
        _opens_sq = _line.count('[') - _line.count(']')
        _opens_br = _line.count('{') - _line.count('}')
        _suffix = ')' * max(0, _opens) + ']' * max(0, _opens_sq) + '}' * max(0, _opens_br)
        _balanced.append(_line + _suffix)
    code = '\n'.join(_balanced)

    return code


def run_blender_code(code: str):
    """
    Sanitise, validate and execute AI-generated code in Blender.
    Pushes an undo step first so the user can Ctrl-Z the changes.
    Returns (success: bool, error_message: str | None).
    """
    # Auto-fix common mistakes before running
    code = sanitise_code(code)

    # Security check before anything runs
    ok, msg = validate_code(code)
    if not ok:
        return False, f"Security check failed: {msg}"

    # Push to Blender's undo stack so the user can undo the generation
    try:
        bpy.ops.ed.undo_push(message="AI Generate")
    except Exception:
        pass  # undo_push may not be available in all contexts

    try:
        import mathutils, bmesh, random, colorsys

        def _safe_set_input(node, name, value):
            """Set a shader node socket by name, trying version aliases if needed."""
            _ALIASES = {
                "Transmission":        ["Transmission", "Transmission Weight"],
                "Transmission Weight": ["Transmission Weight", "Transmission"],
                "Specular":            ["Specular", "Specular IOR Level"],
                "Specular IOR Level":  ["Specular IOR Level", "Specular"],
                "Emission":            ["Emission", "Emission Color"],
                "Emission Color":      ["Emission Color", "Emission"],
                "Sheen":               ["Sheen", "Sheen Weight"],
                "Clearcoat":           ["Clearcoat", "Coat Weight"],
                "Coat Weight":         ["Coat Weight", "Clearcoat"],
                "Subsurface":          ["Subsurface", "Subsurface Weight"],
            }
            for n in _ALIASES.get(name, [name]):
                if n in node.inputs:
                    try:
                        node.inputs[n].default_value = value
                    except (ValueError, TypeError):
                        if isinstance(value, (list, tuple)):
                            curr = node.inputs[n].default_value
                            if hasattr(curr, "__len__"):
                                length = len(curr)
                                v = list(value)
                                if len(v) > length:
                                    node.inputs[n].default_value = v[:length]
                                else:
                                    node.inputs[n].default_value = v + [1.0] * (length - len(v))
                            elif isinstance(curr, (float, int)) and len(value) > 0:
                                node.inputs[n].default_value = value[0]
                    return
            print(f"⚠️  Skipped unknown socket '{name}' on '{node.name}'")

        def _safe_apply_mod(obj, mod_name):
            """Apply a modifier safely on Blender 3.x and 4.x."""
            import bpy as _bpy
            _bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            try:
                with _bpy.context.temp_override(object=obj):
                    _bpy.ops.object.modifier_apply(modifier=mod_name)
            except Exception:
                try:
                    _bpy.ops.object.modifier_apply({"object": obj}, modifier=mod_name)
                except Exception as e2:
                    print(f"⚠️  Could not apply modifier '{mod_name}': {e2}")

        exec_globals = {
            "bpy":        bpy,
            "math":       __import__("math"),
            "mathutils":  mathutils,
            "bmesh":      bmesh,
            "random":     random,
            "colorsys":   colorsys,
            "safe_set":   _safe_set_input,
            "apply_mod":  _safe_apply_mod,
            "__builtins__": builtins,
        }

        # Find a VIEW_3D area — bpy.ops.* require this context to work
        # when called from the Scripting tab or Text Editor.
        view3d_area = None
        view3d_region = None
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    view3d_area = area
                    for region in area.regions:
                        if region.type == 'WINDOW':
                            view3d_region = region
                            break
                if view3d_area:
                    break

        if view3d_area and view3d_region:
            # Run inside a proper VIEW_3D context so all bpy.ops work
            with bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0],
                area=view3d_area,
                region=view3d_region,
                screen=bpy.context.window_manager.windows[0].screen,
            ):
                exec(compile(code, "<ai_generated>", "exec"), exec_globals)
        else:
            # Fallback: run without override (may fail for some ops)
            exec(compile(code, "<ai_generated>", "exec"), exec_globals)

        return True, None

    except Exception as e:
        err = traceback.format_exc()
        print("\n" + "="*60)
        print("❌ AI CODE EXECUTION ERROR:")
        print(err)
        print("="*60)
        return False, err

# =============================================
# SYSTEM PROMPTS
# =============================================
# =============================================
# SYSTEM PROMPTS
# =============================================
BLENDER_SYSTEM_PROMPT = """You are a senior Blender Python (bpy) developer who creates REALISTIC, DETAILED 3D models.
Output ONLY executable Python code — no explanation, no markdown, no comments outside the code.

════════════════════════════════════════════════════
ABSOLUTE RULES — violating any of these is failure:
════════════════════════════════════════════════════
1.  Start with: import bpy, math
2.  FIRST LINE OF LOGIC: clear the scene using ONLY bpy.data (never bpy.ops for deletion):
        for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)
        for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
        for m in list(bpy.data.materials): bpy.data.materials.remove(m)
        for c in list(bpy.data.curves): bpy.data.curves.remove(c)
        for l in list(bpy.data.lights): bpy.data.lights.remove(l)
        for ca in list(bpy.data.cameras): bpy.data.cameras.remove(ca)
    NEVER use bpy.ops.object.select_all() or bpy.ops.object.delete() for clearing.
3.  NEVER use a plain bpy.ops.mesh.primitive_uv_sphere_add() or cube/cylinder
    alone to represent a complex object like a glass, bottle, car, person, etc.
    Always build REAL geometry with one of the approved methods below.
4.  Every object MUST have a named material with Principled BSDF nodes.
5.  Set world background: bpy.context.scene.world.use_nodes = True
6.  Set: bpy.context.scene.frame_end = 120
7.  Add at least one area/point/sun light for proper rendering.
8.  End with: bpy.context.scene.frame_set(1)
9.  Only these imports are permitted: bpy, math, mathutils, random, colorsys

════════════════════════════════════════════════════
APPROVED GEOMETRY TECHNIQUES (use the right one):
════════════════════════════════════════════════════

A) LATHE / REVOLUTION shapes (glasses, bottles, vases, bowls, cups, lamps):
   — Define a 2-D profile as a list of (x, y) points going from bottom to top.
   — Create a CURVE object with a NURBS or POLY spline, set to 3D.
   — Use bpy.ops.object.convert(target='MESH') then apply the Screw modifier:
        mod = obj.modifiers.new('Screw', 'SCREW')
        mod.angle = math.radians(360)
        mod.steps = 32
        mod.render_steps = 32
   — OR: build the vertices manually with a for-loop around 360° and use
     bmesh to create faces between rings.

B) BOOLEAN / CSG (tables with holes, hollowed objects, arches):
   — Create base mesh, create cutter mesh, apply Boolean modifier.

C) SUBDIVISION + SHAPE (cars, animals, organic):
   — Start with a cube, enter edit mode via bmesh, extrude faces/edges,
     then apply Subdivision Surface modifier (levels=2).

D) DIRECT BMESH construction (precise mechanical parts, furniture):
   CORRECT PATTERN:
        mesh = bpy.data.meshes.new("MyMesh")
        obj  = bpy.data.objects.new("MyObj", mesh)
        bpy.context.collection.objects.link(obj)
        bm = bmesh.new()
        # Build with: bm.verts.new((x,y,z)), bm.faces.new([v1,v2,v3,v4])
        # OR use bmesh.ops with EXACT names below — wrong names = crash:
        #   bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
        #   bmesh.ops.translate(bm, verts=new_verts, vec=(0, 0, h))
        #   bmesh.ops.inset_faces(bm, faces=list(bm.faces), thickness=0.1)
        #   bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=2)
        #   bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh); bm.free()
        bpy.context.view_layer.objects.active = obj; obj.select_set(True)
   NEVER use: extrude_face, extrude_faces, inset, subdivide, translate_verts (all wrong names)

E) BEZIER / NURBS curves (text paths, wires, ropes, roads):
   — Use bpy.data.curves.new(), set spline type, set bevel_depth.

F) PARTICLE SYSTEMS / ARRAYS (forests, buildings, crowds):
   — Use Array modifier or Particle System for repeated elements.

════════════════════════════════════════════════════
MATERIALS — always use node-based materials:
════════════════════════════════════════════════════
    mat = bpy.data.materials.new(name="MaterialName")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (R, G, B, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.1
    bsdf.inputs["Metallic"].default_value = 0.0
    # For glass: bsdf.inputs["Transmission"].default_value = 1.0
    #            bsdf.inputs["IOR"].default_value = 1.45
    #            mat.blend_method = 'BLEND'
    obj.data.materials.append(mat)

════════════════════════════════════════════════════
ANIMATION — always animate something meaningful:
════════════════════════════════════════════════════
    obj.rotation_euler = (0, 0, 0)
    obj.keyframe_insert(data_path="rotation_euler", frame=1)
    obj.rotation_euler = (0, 0, math.radians(360))
    obj.keyframe_insert(data_path="rotation_euler", frame=120)

════════════════════════════════════════════════════
LIGHTING TEMPLATE (always include):
════════════════════════════════════════════════════
    bpy.ops.object.light_add(type='AREA', location=(4, -4, 6))
    key = bpy.context.active_object
    key.data.energy = 500
    key.data.size = 3
    bpy.ops.object.light_add(type='AREA', location=(-3, 3, 4))
    fill = bpy.context.active_object
    fill.data.energy = 150
    fill.data.color = (0.8, 0.9, 1.0)

════════════════════════════════════════════════════
CAMERA TEMPLATE (always include):
════════════════════════════════════════════════════
    bpy.ops.object.camera_add(location=(0, -6, 3))
    cam = bpy.context.active_object
    cam.rotation_euler = (math.radians(75), 0, 0)
    bpy.context.scene.camera = cam
"""

CORRECTION_SYSTEM_PROMPT = """Fix this Blender script. Output ONLY the fixed Python code.
Ensure the fix uses proper geometry (curves/bmesh/modifiers), NOT primitive spheres or cubes
as the final shape for complex objects.
Only use these imports: bpy, math, mathutils, random, colorsys"""

# =============================================
# SMART PROMPT BUILDERS
# =============================================

# Maps keywords in the user's prompt to the best geometry technique
_GEOMETRY_HINTS = [
    # (keywords_tuple, technique_hint)
    (
        ("glass", "wine", "goblet", "chalice", "cup", "mug", "vase",
         "bottle", "jar", "bowl", "flask", "decanter", "jug"),
        "lathe",
        "Use a 2-D profile list of (x,y) points + Screw modifier (360°, 32 steps) "
        "to revolve it into a solid of revolution. For a wine glass: base ring → "
        "narrow stem → bowl flare → rim. Apply glass material: Transmission=1.0, IOR=1.45, "
        "Roughness=0.05, blend_method='BLEND'.",
    ),
    (
        ("car", "vehicle", "truck", "bus", "van", "motorbike", "tuk tuk",
         "bajaj", "jeep", "taxi"),
        "subdivision",
        "Build the body from a cube: use bmesh to select top faces, extrude upward "
        "for cabin, extrude side faces for wheel arches. Add Subdivision Surface (levels=2). "
        "Add 4 cylinder wheels with rubber (dark, rough) and chrome hub materials. "
        "Add headlights as small emissive spheres.",
    ),
    (
        ("chair", "table", "furniture", "desk", "bench", "sofa", "shelf", "cabinet"),
        "bmesh",
        "Use bmesh.new() to construct exact rectangular prisms for legs, seat/top surface. "
        "Position each part precisely. Use wood-like material (brown, roughness=0.8). "
        "Dimensions should be realistic (e.g. chair: seat 0.45m high, 0.4x0.4m).",
    ),
    (
        ("human", "person", "character", "figure", "body", "robot", "alien"),
        "subdivision",
        "Build a stylised low-poly figure: torso cube, head sphere, limb cylinders joined "
        "with Boolean or parent relationships. Apply Subdivision Surface. Add armature "
        "with simple IK for a walk/wave animation.",
    ),
    (
        ("building", "house", "tower", "skyscraper", "architecture", "bridge",
         "arch", "wall", "room"),
        "bmesh",
        "Use bmesh extrude operations to build walls, openings for windows/doors via "
        "inset + extrude-inward. Add Array modifier for repeated floor patterns. "
        "Use emission material for window glow at night.",
    ),
    (
        ("tree", "plant", "forest", "leaf", "flower", "nature"),
        "curves",
        "Use a NURBS curve for the trunk/branches with bevel_depth for thickness. "
        "Add Skin modifier or manual mesh for canopy. Use Particle System with "
        "a leaf mesh for foliage.",
    ),
    (
        ("lamp", "light fixture", "chandelier", "lantern"),
        "lathe",
        "Use Screw modifier on a 2-D profile for the shade. Add emissive material "
        "inside the shade. Parent a Point light to the fixture origin.",
    ),
]

_LATHE_EXAMPLE = """
# Example: wine glass via profile + Screw modifier
import bpy, math
for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)

# 2-D profile (x=radius, y=height) from base to rim
profile_points = [
    (0.0,  0.00),   # base centre
    (0.18, 0.00),   # base outer
    (0.18, 0.02),   # base top edge
    (0.03, 0.02),   # stem bottom
    (0.03, 0.30),   # stem top
    (0.04, 0.32),   # bowl base
    (0.14, 0.50),   # bowl mid
    (0.16, 0.68),   # bowl upper
    (0.15, 0.75),   # rim
]
curve_data = bpy.data.curves.new('WineGlassProfile', type='CURVE')
curve_data.dimensions = '3D'
spline = curve_data.splines.new('POLY')
spline.points.add(len(profile_points) - 1)
for i, (x, y) in enumerate(profile_points):
    spline.points[i].co = (x, 0, y, 1)
profile_obj = bpy.data.objects.new('WineGlassProfile', curve_data)
bpy.context.collection.objects.link(profile_obj)
bpy.context.view_layer.objects.active = profile_obj
profile_obj.select_set(True)
bpy.ops.object.convert(target='MESH')
screw = profile_obj.modifiers.new('Screw', 'SCREW')
screw.angle = math.radians(360); screw.steps = 48; screw.render_steps = 48
screw.screw_offset = 0; screw.axis = 'Z'
bpy.ops.object.modifier_apply(modifier='Screw')
# ... then add material, camera, lights, animation
"""

def _detect_geometry_hint(user_prompt: str):
    """Return (technique_name, hint_text) for the prompt, or (None, '') if generic."""
    lower = user_prompt.lower()
    for keywords, technique, hint in _GEOMETRY_HINTS:
        if any(kw in lower for kw in keywords):
            return technique, hint
    return None, ""


_STYLE_INSTRUCTIONS = {
    'REALISTIC':  "Use photorealistic PBR materials: Principled BSDF with realistic roughness/metallic values. "
                  "Add HDRI-style 3-point lighting (key, fill, rim). Use Cycles-quality material settings.",
    'CYBERPUNK':  "Dark environment. Use Emission nodes for neon glowing elements (cyan, magenta, yellow). "
                  "Add volumetric fog: world volume scatter. Dark metallic surfaces with scratches (bump map).",
    'LOWPOLY':    "Keep geometry intentionally low-poly (no subdivision). Use flat shading: "
                  "mesh.use_auto_smooth=False. Bright pastel colors, minimal detail.",
    'CARTOON':    "Bright saturated solid colors. Roughness=1.0, Metallic=0. "
                  "Slightly exaggerate proportions for cartoon effect. Strong key light from above.",
    'SCIFI':      "Metallic and emissive materials dominant. Add panel details via bump/normal maps. "
                  "Blue/white/orange color scheme. Glow effects via bloom (use_bloom=True in EEVEE).",
    'NATURE':     "Earth tones: greens, browns, ochres. Roughness=0.8-1.0 for organic feel. "
                  "Use subsurface scattering for leaves/skin. Soft diffuse lighting.",
    'PRODUCT':    "Pure white world background (world color = (1,1,1,1)). "
                  "Soft shadow catcher plane beneath object. Chrome and matte material variants. "
                  "Camera at 35mm focal length.",
}

def build_generation_prompt(user_prompt: str, style: str = 'NONE') -> str:
    """
    Build a detailed generation prompt that injects the correct geometry
    technique and optional style preset.
    """
    technique, hint = _detect_geometry_hint(user_prompt)

    geometry_section = ""
    if technique == "lathe":
        geometry_section = f"""
GEOMETRY REQUIREMENT — THIS IS A LATHE/REVOLUTION OBJECT:
{hint}

Reference example structure:
{_LATHE_EXAMPLE}
"""
    elif hint:
        geometry_section = f"""
GEOMETRY REQUIREMENT:
{hint}
"""
    else:
        geometry_section = """
GEOMETRY REQUIREMENT:
Build proper, detailed geometry using bmesh, modifiers, or curve-based methods.
Do NOT use a single primitive (sphere/cube/cylinder) as the final object.
Combine multiple primitives, use Loop Cut, Bevel, Subdivision, or Screw modifiers
to get a realistic result.
"""

    style_section = ""
    if style and style != 'NONE' and style in _STYLE_INSTRUCTIONS:
        style_section = f"""
VISUAL STYLE — apply this throughout:
{_STYLE_INSTRUCTIONS[style]}
"""

    return f"""Create a complete, production-quality Blender Python script for:

    "{user_prompt}"

{geometry_section}
{style_section}
CHECKLIST — every item below MUST appear in your code:
[ ] Scene cleared at the very start
[ ] Object built with real geometry (NOT a lone primitive sphere/cube)
[ ] Named Principled BSDF material(s) applied
[ ] Key light (AREA, 500 energy) + fill light (AREA, 150 energy)
[ ] Camera positioned and set as scene camera
[ ] At least one animation (rotation, location, or shape key) over 120 frames
[ ] bpy.context.scene.frame_end = 120
[ ] bpy.context.scene.frame_set(1)

Output ONLY the Python code. No explanations. No markdown fences."""


def build_refine_prompt(existing_code: str, change_request: str) -> str:
    """Build a prompt that refines existing code while preserving geometry quality."""
    technique, hint = _detect_geometry_hint(change_request)
    extra = f"\nIf the change involves geometry, use this technique:\n{hint}\n" if hint else ""
    return (
        f"Modify the following Blender Python script.\n\n"
        f"REQUESTED CHANGES:\n{change_request}\n"
        f"{extra}\n"
        f"EXISTING CODE:\n{existing_code}\n\n"
        f"Rules:\n"
        f"- Keep all working geometry intact unless explicitly told to change it\n"
        f"- Do NOT replace detailed geometry with simple primitives\n"
        f"- Maintain existing materials and lighting\n"
        f"- Output ONLY the complete modified Python code"
    )


# Common Blender API mistakes the AI makes — shown to the model on every fix attempt
_COMMON_BLENDER_MISTAKES = """
AVAILABLE HELPER FUNCTIONS (already in scope — use them instead of raw API):
  safe_set(node, "Socket Name", value)  — sets any BSDF socket safely (handles 3.x/4.x renames)
  apply_mod(obj, "ModifierName")        — applies a modifier safely on both Blender 3.x and 4.x

CORRECT bmesh.ops OPERATOR NAMES (the error is almost certainly a wrong name here):
  bmesh.ops.extrude_face_region(bm, geom=faces)         # extrude faces
  bmesh.ops.extrude_discrete_faces(bm, faces=faces)     # extrude individual faces
  bmesh.ops.extrude_edge_only(bm, edges=edges)          # extrude edges
  bmesh.ops.extrude_vert_indiv(bm, verts=verts)         # extrude verts
  bmesh.ops.inset_faces(bm, faces=faces, thickness=0.1, depth=0.0)
  bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1)
  bmesh.ops.bevel(bm, geom=edges, offset=0.05, segments=2)
  bmesh.ops.translate(bm, verts=verts, vec=(0,0,1))
  bmesh.ops.rotate(bm, verts=verts, cent=(0,0,0), matrix=mathutils.Matrix.Rotation(angle,3,'Z'))
  bmesh.ops.scale(bm, verts=verts, vec=(1,1,2))
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
  bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
  bmesh.ops.delete(bm, geom=geom, context='FACES')
  bmesh.ops.spin(bm, geom=geom, angle=math.radians(360), steps=32, axis=(0,0,1), cent=(0,0,0))
  bmesh.ops.mirror(bm, geom=geom, merge_dist=0.001, axis='X')
  bmesh.ops.create_cube(bm, size=1.0)
  bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)

NEVER USE (these names do NOT exist in bmesh.ops):
  ❌ bmesh.ops.extrude_face()        → use extrude_face_region
  ❌ bmesh.ops.extrude_faces()       → use extrude_face_region
  ❌ bmesh.ops.extrude_edge()        → use extrude_edge_only
  ❌ bmesh.ops.inset()               → use inset_faces
  ❌ bmesh.ops.inset_region()        → use inset_faces
  ❌ bmesh.ops.subdivide()           → use subdivide_edges
  ❌ bmesh.ops.translate_verts()     → use translate
  ❌ bmesh.ops.normals_make_consistent() → use recalc_face_normals
  ❌ bmesh.ops.delete_faces()        → use delete with context='FACES'
  ❌ bmesh.ops.loop_cut()            → use subdivide_edges
  ❌ bmesh.ops.remove_doubles()      — exists, but dist kwarg required
  ❌ bm.create_box()                 → use bmesh.ops.create_cube(bm, size=1.0)
  ❌ bmesh.ops.create_box()          → use bmesh.ops.create_cube(bm, size=1.0)

KNOWN BLENDER API ISSUES TO CHECK AND FIX:
1. If error says BMeshOpsModule: operator "X" — the bmesh operator name is wrong.
   Replace with a correct name from the list above.
2. modifier_apply — always use the helper: apply_mod(obj, mod.name)
3. "IndexError: BMElemSeq[index]: outdated internal index table" — whenever you access `bm.verts[i]`, `bm.edges[i]`, or `bm.faces[i]`, you MUST first call `bm.verts.ensure_lookup_table()`, `bm.edges.ensure_lookup_table()`, and `bm.faces.ensure_lookup_table()` immediately before the lookup.
3. Setting active object: bpy.context.view_layer.objects.active = obj; obj.select_set(True)
4. bmesh context: NEVER call bpy.ops.object.mode_set() when using bmesh.new().
   Use bm = bmesh.new(); bm.from_mesh(mesh) instead of entering Edit mode.
5. Creating mesh via bmesh (no bpy.ops needed):
   mesh = bpy.data.meshes.new('Name')
   obj  = bpy.data.objects.new('Name', mesh)
   bpy.context.collection.objects.link(obj)
   bm = bmesh.new(); [build geometry]; bm.to_mesh(mesh); bm.free()
6. Screw modifier axis: screw.axis = 'Z'  (NOT 'Z_AXIS')
7. Keyframe: obj.keyframe_insert(data_path="rotation_euler", frame=1)
8. Glass material: safe_set(bsdf, "Transmission", 1.0)  — works on 3.x and 4.x
9. Never use bpy.ops inside a loop without resetting active object each iteration.
10. All socket inputs: use safe_set(node, "Name", value) — never .inputs["X"].default_value =
11. RENAMED PRIMITIVE KWARGS (Blender 4.x — these crash with "keyword invalid"):
    create_uvsphere / primitive_uv_sphere_add:  diameter= → radius=
    primitive_ico_sphere_add:                   diameter= → radius=,  subdivision= → subdivisions=
    primitive_cylinder_add:                     diameter= → radius=
    primitive_cone_add:                         diameter1= → radius1=,  diameter2= → radius2=
    primitive_circle_add:                       diameter= → radius=
    primitive_torus_add:                        segments= → major_segments=
    light_add:                                  energy= is NOT a valid kwarg — set obj.data.energy after
12. "AttributeError: 'Mesh' object has no attribute 'scale'" / 'location' / 'rotation_euler':
    You are trying to transform the Mesh data block directly. You MUST apply .scale, .location, and .rotation_euler to the Object (bpy.types.Object), NOT the Mesh (bpy.types.Mesh).
13. "TypeError: expected 'Mesh' type found 'BMesh' instead":
    Never pass a bmesh directly into `bpy.data.objects.new("Name", bm)`. You MUST convert it to a Mesh first:
    `mesh = bpy.data.meshes.new("Name"); bm.to_mesh(mesh); obj = bpy.data.objects.new("Name", mesh)`
14. "KeyError: 'bpy_prop_collection[key]: key "X" not found'":
    When modifying a newly created modifier, do not look it up by name `obj.modifiers['Subsurf']`. Store it in a variable immediately:
    `mod = obj.modifiers.new(name='Subsurf', type='SUBSURF'); mod.levels = 2`
"""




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

# =============================================
# OPERATORS
# =============================================
class BLENDERAI_OT_RefreshModels(bpy.types.Operator):
    bl_idname = "blenderai.refresh_models"
    bl_label = "Refresh Models"
    bl_description = "Clear model cache and re-fetch from Ollama"

    def execute(self, context):
        state.cached_models = []
        state.cached_url = ""
        get_ollama_models()  # Re-populate
        self.report({'INFO'}, "Models refreshed!")
        return {'FINISHED'}


class BLENDERAI_OT_Generate(bpy.types.Operator):
    bl_idname = "blenderai.generate"
    bl_label = "Generate"
    bl_description = "Generate Blender code from your prompt"
    _timer = None
    _attempt = 0  # tracks auto-correction retries on main thread

    def _finish(self, context, props, cancel=False):
        """Remove timer and trigger a redraw."""
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        for area in context.screen.areas:
            area.tag_redraw()
        return {'CANCELLED'} if cancel else {'FINISHED'}

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        props = context.scene.blender_ai_props

        # ── Still waiting for the background thread ──────────────
        if not state.done:
            elapsed = time.time() - state.start_time if state.start_time else 0
            props.status = f"{state.status or '🤖 Thinking...'} ({elapsed:.0f}s)"
            return {'PASS_THROUGH'}

        # ── Thread finished — now we are on the MAIN THREAD ──────
        # Safe to call bpy here.

        if not state.code:
            # Network/AI error — nothing to run
            err = state.error or "AI returned empty response"
            props.last_error = err
            props.status = f"❌ {err[:55]}"
            return self._finish(context, props, cancel=True)

        # Run the code on the main thread
        props.status = f"⚙️ Running code (attempt {self._attempt + 1})..."
        success, run_error = run_blender_code(state.code)

        if success:
            props.generated_code = state.code
            state.history.append(state.code)
            state.history_index = len(state.history) - 1
            state.elapsed = time.time() - state.start_time
            state.busy = False
            props.last_elapsed = f"{state.elapsed:.1f}s"
            props.status = f"✅ Done with {props.model}! ({state.elapsed:.1f}s)"
            return self._finish(context, props)

        # Execution failed — try auto-correction (up to MAX_RETRIES)
        self._attempt += 1
        if self._attempt >= MAX_RETRIES:
            props.generated_code = state.code
            state.busy = False
            # Store full error for the Copy button, show short hint in status
            err_lines = [l.strip() for l in (run_error or "").splitlines() if l.strip()]
            hint = err_lines[-1][:52] if err_lines else "unknown error"
            props.last_error = run_error or "Unknown error"
            props.status = f"❌ {hint}"
            print(f"\n❌ FINAL ERROR after {MAX_RETRIES} attempts:\n{run_error}")
            return self._finish(context, props, cancel=True)

        # Kick off a correction fetch in a new background thread
        props.status = f"⚠️ Error — asking {props.model} to fix (attempt {self._attempt + 1})..."
        bad_code = state.code
        model = props.model
        state.done = False
        state.code = ""
        state.error = ""

        def _correction_thread():
            global state
            try:
                fixed = _fetch_correction_from_ollama(bad_code, run_error, model)
                state.code = fixed
            except Exception as e:
                state.error = str(e)
                state.code = bad_code
            finally:
                state.done = True

        state.thread = threading.Thread(target=_correction_thread, daemon=True)
        state.thread.start()
        return {'PASS_THROUGH'}

    def execute(self, context):
        props = context.scene.blender_ai_props

        if not props.prompt.strip():
            props.status = "❌ Enter a prompt!"
            return {'CANCELLED'}

        if not find_ollama_url():
            props.status = "❌ Ollama not running! Start with: ollama serve"
            return {'CANCELLED'}

        self._attempt = 0
        state.code = ""
        state.error = ""
        state.done = False
        state.busy = True
        state.start_time = time.time()
        state.elapsed = 0.0
        state.status = f"🤖 Connecting to {props.model}..."
        props.status = state.status
        props.last_elapsed = ""

        full_prompt = build_generation_prompt(props.prompt, style=props.style_preset)

        state.thread = threading.Thread(
            target=_fetch_code_from_ollama,
            args=(full_prompt, BLENDER_SYSTEM_PROMPT, props.model,
                  props.temperature, props.max_tokens),
            daemon=True,
        )
        state.thread.start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}


class BLENDERAI_OT_Refine(bpy.types.Operator):
    """Refine the current scene — async fetch, main-thread execution."""
    bl_idname = "blenderai.refine"
    bl_label = "Refine Scene"
    _timer = None
    _attempt = 0

    def _finish(self, context, props, cancel=False):
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        for area in context.screen.areas:
            area.tag_redraw()
        return {'CANCELLED'} if cancel else {'FINISHED'}

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        props = context.scene.blender_ai_props

        if not state.done:
            props.status = state.status or "🔧 Refining..."
            return {'PASS_THROUGH'}

        # Main thread — safe to call bpy
        if not state.code:
            props.status = f"❌ {state.error[:80]}" if state.error else "❌ Empty response"
            return self._finish(context, props, cancel=True)

        props.status = f"⚙️ Applying changes (attempt {self._attempt + 1})..."
        success, run_error = run_blender_code(state.code)

        if success:
            props.generated_code = state.code
            state.history.append(state.code)
            state.history_index = len(state.history) - 1
            props.status = "✅ Refined!"
            props.refine_prompt = ""
            return self._finish(context, props)

        self._attempt += 1
        if self._attempt >= MAX_RETRIES:
            props.generated_code = state.code
            props.status = "❌ Refinement failed after retries"
            return self._finish(context, props, cancel=True)

        props.status = f"⚠️ Fixing refinement error (attempt {self._attempt + 1})..."
        bad_code = state.code
        model = props.model
        state.done = False
        state.code = ""
        state.error = ""

        def _correction_thread():
            global state
            try:
                fixed = _fetch_correction_from_ollama(bad_code, run_error, model)
                state.code = fixed
            except Exception as e:
                state.error = str(e)
                state.code = bad_code
            finally:
                state.done = True

        state.thread = threading.Thread(target=_correction_thread, daemon=True)
        state.thread.start()
        return {'PASS_THROUGH'}

    def execute(self, context):
        props = context.scene.blender_ai_props

        if not props.refine_prompt.strip():
            props.status = "❌ Enter refinement instructions!"
            return {'CANCELLED'}
        if not props.generated_code:
            props.status = "❌ Generate something first!"
            return {'CANCELLED'}
        if not find_ollama_url():
            props.status = "❌ Ollama not running!"
            return {'CANCELLED'}

        self._attempt = 0
        state.code = ""
        state.error = ""
        state.done = False
        state.status = "🔧 Sending to model..."
        props.status = state.status

        full_prompt = build_refine_prompt(props.generated_code, props.refine_prompt)

        state.thread = threading.Thread(
            target=_fetch_code_from_ollama,
            args=(full_prompt, BLENDER_SYSTEM_PROMPT, props.model,
                  props.temperature, props.max_tokens),
            daemon=True,
        )
        state.thread.start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}


class BLENDERAI_OT_HistoryPrev(bpy.types.Operator):
    bl_idname = "blenderai.history_prev"
    bl_label = "← Previous"
    bl_description = "Restore previous AI generation"

    def execute(self, context):
        props = context.scene.blender_ai_props
        if state.history_index <= 0:
            props.status = "⚠️ No earlier generation"
            return {'CANCELLED'}
        state.history_index -= 1
        code = state.history[state.history_index]
        props.generated_code = code
        run_blender_code(code)
        props.status = f"↩️ Restored generation {state.history_index + 1}/{len(state.history)}"
        return {'FINISHED'}


class BLENDERAI_OT_HistoryNext(bpy.types.Operator):
    bl_idname = "blenderai.history_next"
    bl_label = "Next →"
    bl_description = "Restore next AI generation"

    def execute(self, context):
        props = context.scene.blender_ai_props
        if state.history_index >= len(state.history) - 1:
            props.status = "⚠️ Already at latest generation"
            return {'CANCELLED'}
        state.history_index += 1
        code = state.history[state.history_index]
        props.generated_code = code
        run_blender_code(code)
        props.status = f"↪️ Generation {state.history_index + 1}/{len(state.history)}"
        return {'FINISHED'}


class BLENDERAI_OT_ViewCode(bpy.types.Operator):
    bl_idname = "blenderai.view_code"
    bl_label = "View Code"

    def execute(self, context):
        props = context.scene.blender_ai_props
        code = props.generated_code
        if not code:
            props.status = "❌ No code yet!"
            return {'CANCELLED'}

        text_name = f"AI_Code_{props.model.replace(':', '_')}"
        text = bpy.data.texts.get(text_name) or bpy.data.texts.new(text_name)
        text.clear()
        text.write(f"# Generated with {props.model}\n")
        text.write(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        text.write("# " + "=" * 50 + "\n\n")
        text.write(code)

        props.status = f"📝 Code saved to '{text_name}'"
        return {'FINISHED'}


class BLENDERAI_OT_ClearScene(bpy.types.Operator):
    bl_idname = "blenderai.clear_scene"
    bl_label = "Clear Scene"

    def execute(self, context):
        for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)
        for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
        for m in list(bpy.data.materials): bpy.data.materials.remove(m)
        for c in list(bpy.data.curves): bpy.data.curves.remove(c)
        for l in list(bpy.data.lights): bpy.data.lights.remove(l)
        for ca in list(bpy.data.cameras): bpy.data.cameras.remove(ca)
        context.scene.blender_ai_props.status = "🗑️ Scene cleared!"
        return {'FINISHED'}


class BLENDERAI_OT_SetPrompt(bpy.types.Operator):
    bl_idname = "blenderai.set_prompt"
    bl_label = "Set Prompt"
    prompt_text: bpy.props.StringProperty()

    def execute(self, context):
        context.scene.blender_ai_props.prompt = self.prompt_text
        return {'FINISHED'}


class BLENDERAI_OT_QuickRender(bpy.types.Operator):
    bl_idname = "blenderai.quick_render"
    bl_label = "Quick Render"
    bl_description = "Set render engine and launch a viewport render"

    def execute(self, context):
        props = context.scene.blender_ai_props
        scene = context.scene

        # Apply chosen engine
        scene.render.engine = props.render_engine

        # Sensible render defaults
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        scene.render.resolution_percentage = 100

        if props.render_engine == 'CYCLES':
            scene.cycles.samples = 128
            scene.cycles.use_denoising = True
        else:
            # EEVEE
            try:
                scene.eevee.taa_render_samples = 64
                scene.eevee.use_bloom = True
                scene.eevee.use_ssr = True
            except Exception:
                pass

        bpy.ops.render.render('INVOKE_DEFAULT')
        props.status = f"🎬 Rendering with {props.render_engine}..."
        return {'FINISHED'}


class BLENDERAI_OT_SaveRender(bpy.types.Operator):
    bl_idname = "blenderai.save_render"
    bl_label = "Save Last Render"
    bl_description = "Save the last rendered image to desktop"
    filepath: bpy.props.StringProperty(subtype='FILE_PATH')

    def invoke(self, context, event):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = f"//{ts}_ai_render.png"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        img = bpy.data.images.get("Render Result")
        if not img:
            context.scene.blender_ai_props.status = "❌ No render result yet"
            return {'CANCELLED'}
        img.save_render(bpy.path.abspath(self.filepath))
        context.scene.blender_ai_props.status = f"💾 Saved to {self.filepath}"
        return {'FINISHED'}


class BLENDERAI_OT_ExportCode(bpy.types.Operator):
    bl_idname = "blenderai.export_code"
    bl_label = "Export .py"
    bl_description = "Save generated code as a standalone .py file"
    filepath: bpy.props.StringProperty(subtype='FILE_PATH')

    def invoke(self, context, event):
        props = context.scene.blender_ai_props
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_safe = props.model.replace(":", "_").replace("/", "_")
        self.filepath = f"//{ts}_{model_safe}.py"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        props = context.scene.blender_ai_props
        if not props.generated_code:
            props.status = "❌ No code to export"
            return {'CANCELLED'}
        path = bpy.path.abspath(self.filepath)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"# Generated by Blender AI Agent\n")
            f.write(f"# Model: {props.model}\n")
            f.write(f"# Prompt: {props.prompt}\n")
            f.write(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(props.generated_code)
        props.status = f"💾 Exported to {self.filepath}"
        return {'FINISHED'}


class BLENDERAI_OT_CancelGeneration(bpy.types.Operator):
    bl_idname = "blenderai.cancel_generation"
    bl_label = "Cancel"
    bl_description = "Stop the current generation"

    def execute(self, context):
        # Signal the state — the modal will see busy=False and finish
        state.done = True
        state.busy = False
        state.error = "Cancelled by user"
        context.scene.blender_ai_props.status = "🛑 Cancelled"
        return {'FINISHED'}


class BLENDERAI_OT_UseCustomPrompt(bpy.types.Operator):
    bl_idname = "blenderai.use_custom_prompt"
    bl_label = "Use Custom Prompt"
    slot: bpy.props.IntProperty()

    def execute(self, context):
        props = context.scene.blender_ai_props
        text = getattr(props, f"custom_prompt_{self.slot}", "").strip()
        if text:
            props.prompt = text
            props.status = f"📋 Loaded custom prompt {self.slot}"
        return {'FINISHED'}


class BLENDERAI_OT_CopyError(bpy.types.Operator):
    bl_idname = "blenderai.copy_error"
    bl_label = "Copy Error"
    bl_description = "Copy the full error message to clipboard"

    def execute(self, context):
        err = context.scene.blender_ai_props.last_error
        if not err:
            self.report({'WARNING'}, "No error to copy")
            return {'CANCELLED'}
        context.window_manager.clipboard = err
        self.report({'INFO'}, "Error copied to clipboard!")
        return {'FINISHED'}

# =============================================
# PANEL UI
# =============================================
class BLENDERAI_PT_Panel(bpy.types.Panel):
    bl_label = "🤖 AI Blender Agent"
    bl_idname = "BLENDERAI_PT_Panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'AI Agent'

    def draw(self, context):
        layout = self.layout
        props = context.scene.blender_ai_props
        is_busy = state.busy

        # ── Provider & Model ───────────────────────────────────────
        box = layout.box()
        box.prop(props, "api_provider", expand=True)

        if props.api_provider == 'OLLAMA':
            box.label(text="🧠 Local Ollama AI", icon='TOOL_SETTINGS')
            row = box.row(align=True)
            row.prop(props, "model", text="")
            row.operator("blenderai.refresh_models", text="", icon='FILE_REFRESH')
        elif props.api_provider == 'OPENAI':
            box.label(text="🌐 Online API (OpenAI Compatible)", icon='URL')
            box.prop(props, "online_api_url")
            box.prop(props, "online_api_key")
            box.prop(props, "online_model")
        elif props.api_provider == 'ANTHROPIC':
            box.label(text="🤖 Online API (Anthropic Claude)", icon='URL')
            # Only show API URL if they really want to override, defaults to api.anthropic.com internally
            box.prop(props, "online_api_key")
            box.prop(props, "online_model")

        # ── Advanced settings (collapsible) ───────────────────────
        adv_row = box.row()
        adv_row.prop(props, "show_settings", icon='TRIA_DOWN' if props.show_settings else 'TRIA_RIGHT',
                     emboss=False)
        if props.show_settings:
            box.prop(props, "temperature", slider=True)
            box.prop(props, "max_tokens")
            box.prop(props, "render_engine", text="Renderer")

        layout.separator()

        # ── Status bar ───────────────────────────────────────────
        status_box = layout.box()
        status = props.status
        if status.startswith("✅"):
            icon = 'CHECKMARK'
            status_box.alert = False
        elif status.startswith("❌"):
            icon = 'ERROR'
            status_box.alert = True
        elif status.startswith("⚠️"):
            icon = 'ERROR'
        else:
            icon = 'TIME' if is_busy else 'INFO'
        # Show up to 2 lines of status (each 55 chars) so it wraps nicely
        lines = [status[i:i+55] for i in range(0, min(len(status), 110), 55)]
        for i, line in enumerate(lines):
            status_box.label(text=line, icon=icon if i == 0 else 'BLANK1')
        if props.last_elapsed:
            status_box.label(text=f"⏱ Last: {props.last_elapsed}", icon='BLANK1')
        # Copy Error button — only visible when there is an error
        if props.last_error and status.startswith("❌"):
            err_row = status_box.row(align=True)
            err_row.operator("blenderai.copy_error", text="📋 Copy Full Error", icon='COPYDOWN')

        layout.separator()

        # ── Generate section ─────────────────────────────────────
        gen_box = layout.box()
        gen_box.label(text="✨ Generate:", icon='SHADERFX')

        # Style preset
        gen_box.prop(props, "style_preset", text="Style")
        gen_box.prop(props, "prompt", text="")

        if is_busy:
            # Show animated cancel button while generating
            row = gen_box.row(align=True)
            row.scale_y = 1.4
            row.operator("blenderai.cancel_generation", text="⏹ Cancel", icon='CANCEL')
        else:
            row = gen_box.row(align=True)
            row.scale_y = 1.4
            row.operator("blenderai.generate", text="🚀 Generate & Run", icon='PLAY')

        layout.separator()

        # ── Refine section ───────────────────────────────────────
        if props.generated_code:
            refine_box = layout.box()
            refine_box.label(text="🔧 Refine:", icon='TOOL_SETTINGS')
            refine_box.prop(props, "refine_prompt", text="")
            refine_box.operator("blenderai.refine", text="✏️ Apply Changes", icon='FILE_REFRESH')

            # History navigation
            if len(state.history) > 1:
                hist_row = refine_box.row(align=True)
                hist_row.operator("blenderai.history_prev", text="← Prev", icon='TRIA_LEFT')
                hist_row.label(text=f"{state.history_index + 1}/{len(state.history)}")
                hist_row.operator("blenderai.history_next", text="Next →", icon='TRIA_RIGHT')

            layout.separator()

        # ── Render section ───────────────────────────────────────
        render_box = layout.box()
        render_box.label(text="🎬 Render:", icon='RENDER_STILL')
        row = render_box.row(align=True)
        row.operator("blenderai.quick_render", text="Render", icon='RENDER_STILL')
        row.operator("blenderai.save_render",  text="Save",   icon='IMAGE_DATA')

        layout.separator()

        # ── Tools ────────────────────────────────────────────────
        tools_box = layout.box()
        tools_box.label(text="🛠️ Tools:", icon='PREFERENCES')
        row = tools_box.row(align=True)
        row.operator("blenderai.view_code",   text="View Code", icon='TEXT')
        row.operator("blenderai.export_code", text="Export .py", icon='EXPORT')
        row.operator("blenderai.clear_scene", text="Clear",     icon='TRASH')

        layout.separator()

        # ── Quick Prompts (built-in) ──────────────────────────────
        quick_box = layout.box()
        quick_box.label(text="⚡ Quick Prompts:", icon='LIGHT')
        quick_prompts = [
            ("🚗 Cyberpunk tuk tuk",    "Flying cyberpunk bajaj tuk tuk with neon cyan lights"),
            ("🏙️ Stone Town night",     "Zanzibar Stone Town 3D scene at night with glowing lanterns"),
            ("🍷 Wine glass",           "Elegant wine glass with red wine, realistic glass material"),
            ("🪑 Wooden chair",         "Detailed wooden chair with cushion, realistic wood material"),
            ("💡 Desk lamp",            "Articulated metal desk lamp with warm glow"),
            ("🚀 Rocket launch",        "Sci-fi rocket launching with fire and smoke particles"),
            ("🌊 Ocean wave",           "Animated ocean wave with foam and splash effects"),
            ("📦 Product viz",          "Perfume bottle on white studio background, luxury product viz"),
        ]
        for label, prompt_text in quick_prompts:
            op = quick_box.operator("blenderai.set_prompt", text=label, icon='RADIOBUT_OFF')
            op.prompt_text = prompt_text

        layout.separator()

        # ── Custom Prompts (collapsible) ──────────────────────────
        cust_box = layout.box()
        cust_row = cust_box.row()
        cust_row.prop(props, "show_custom_prompts",
                      icon='TRIA_DOWN' if props.show_custom_prompts else 'TRIA_RIGHT',
                      emboss=False)
        if props.show_custom_prompts:
            for slot in range(1, 4):
                row = cust_box.row(align=True)
                row.prop(props, f"custom_prompt_{slot}", text=f"{slot}.")
                op = row.operator("blenderai.use_custom_prompt", text="", icon='PLAY')
                op.slot = slot
                save_op = row.operator("blenderai.set_prompt", text="", icon='COPYDOWN')
                text_val = getattr(props, f"custom_prompt_{slot}", "")
                save_op.prompt_text = text_val if text_val else ""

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
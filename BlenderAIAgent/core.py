import bpy
import json
import urllib.request
import urllib.error
import re
import ast
import traceback
import builtins
import time
import threading
from typing import List
from dataclasses import dataclass, field
from datetime import datetime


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

    # Fix 14: AI sometimes writes plain English describing what it's doing in the middle of the code,
    # causing SyntaxErrors. We use AST to iteratively find and comment out English-only lines.
    import ast
    lines = code.split('\n')
    iters = 0
    while iters < 50: # prevent infinite loop
        iters += 1
        try:
            ast.parse('\n'.join(lines))
            break
        except SyntaxError as e:
            if e.lineno is not None:
                err_line = e.lineno - 1
                bad_text = lines[err_line].strip()
                # A heuristic: if the line doesn't contain any python symbols (=, (, ., [, ') it's probably english
                if bad_text and not any(c in bad_text for c in "=(.[{'\":+*/-"):
                    lines[err_line] = "# SILENCED HALLUCINATION: " + lines[err_line]
                else:
                    break # It's a real syntax error (e.g. missing paren) we can't safely hide
            else:
                break
    code = '\n'.join(lines)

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
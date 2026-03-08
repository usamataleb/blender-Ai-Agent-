import math
import mathutils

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
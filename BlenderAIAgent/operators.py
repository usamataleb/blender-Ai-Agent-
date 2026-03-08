import bpy
import time
import threading
from datetime import datetime
from .core import state, find_ollama_url, get_ollama_models, run_blender_code
from .prompts import BLENDER_SYSTEM_PROMPT, build_generation_prompt, build_refine_prompt
from .execution import _fetch_code_from_ollama, _fetch_correction_from_ollama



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

        # Execution failed — try auto-correction (up to 3)
        self._attempt += 1
        if self._attempt >= 3:
            props.generated_code = state.code
            state.busy = False
            # Store full error for the Copy button, show short hint in status
            err_lines = [l.strip() for l in (run_error or "").splitlines() if l.strip()]
            hint = err_lines[-1][:52] if err_lines else "unknown error"
            props.last_error = run_error or "Unknown error"
            props.status = f"❌ {hint}"
            print(f"\n❌ FINAL ERROR after {3} attempts:\n{run_error}")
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
        if self._attempt >= 3:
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
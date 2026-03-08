import bpy
from .core import state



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
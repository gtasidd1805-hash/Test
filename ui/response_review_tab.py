"""src/ui/response_review_tab.py — 'Response Review' tab: toggle, hotkeys, edit/strip + confirm."""

import logging
import gradio as gr

from src.review_manager import get_review_manager


def create_response_review_tab(config):

    def _get_value(identifier: str, fallback):
        try:
            return config.definitions.get_config_value_definition(identifier).value
        except Exception:
            return fallback

    def _persist(identifier: str, value) -> None:
        try:
            cv = config.definitions.get_config_value_definition(identifier)
            cv.value = value
            try:
                config._ConfigLoader__write_config_state(config.definitions)
            except Exception:
                pass
            config.update_config_loader_with_changed_config_values()
        except Exception as e:
            logging.error(f"Response Review: failed to save '{identifier}': {e}")

    gr.Markdown(
        "### 🎙️ Response Review — confirm before TTS\n"
        "When **enabled**, every NPC response is held after the LLM finishes — **nothing is sent to TTS** "
        "until you confirm it. Toggle it on/off mid-conversation whenever you like.\n\n"
        "**While a response is held you can:**\n"
        "- **✅ Confirm** → the response goes to TTS and plays in-game as usual.\n"
        "- **🔄 Delete + regenerate** → the response is thrown away (never written to history) and the LLM tries again.\n"
        "- **❌ Delete + back to my turn** → the response is thrown away and it's your turn again — retype/re-speak your line.\n"
        "- **✏️ Edit / strip** the text below before confirming. Your edited version is re-parsed, so "
        "narration markers (`*...*`, `(...)`, `[...]`) still follow your normal narration settings "
        "(cut from TTS, or spoken by the narrator) and `Name:` prefixes still work in multi-NPC conversations.\n\n"
        "⚠️ Notes: don't speak into the mic while a response is held (it will interrupt once the response plays). "
        "In radiant (NPC↔NPC) conversations, 'back to my turn' just lets the NPCs continue."
    )

    enabled_cb = gr.Checkbox(
        label="Enable response review (hold NPC responses for confirmation before TTS)",
        value=bool(_get_value("response_review_enabled", False)),
    )
    toggle_status = gr.Markdown("")

    gr.Markdown(
        "**Hotkeys** — single key names as used by the `keyboard` library "
        "(e.g. `y`, `u`, `o`, `f1`, `enter`, `space`). Avoid keys your game/mods already use."
    )
    with gr.Row():
        confirm_key_tb = gr.Textbox(label="✅ Confirm → TTS", value=str(_get_value("response_review_confirm_key", "y")), max_lines=1)
        regen_key_tb = gr.Textbox(label="🔄 Delete + regenerate", value=str(_get_value("response_review_regen_key", "u")), max_lines=1)
        back_key_tb = gr.Textbox(label="❌ Delete + back to my turn", value=str(_get_value("response_review_back_key", "o")), max_lines=1)
    keys_status = gr.Markdown("")

    gr.Markdown("---")

    pending_status = gr.Markdown("**Status:** no response is currently waiting for review.")
    pending_box = gr.Textbox(
        label="Held NPC response — edit / strip below, then Confirm",
        lines=10, max_lines=30, interactive=True,
        placeholder="Nothing held right now. When a response is held, click Refresh.",
    )
    with gr.Row():
        refresh_btn = gr.Button("🔄 Refresh", variant="secondary")
        confirm_btn = gr.Button("✅ Confirm → send to TTS", variant="primary", interactive=False)
        regen_btn = gr.Button("🔄 Delete + regenerate", variant="secondary", interactive=False)
        back_btn = gr.Button("❌ Delete + back to my turn", variant="stop", interactive=False)
    action_status = gr.Markdown("")

    # 6 outputs — every handler below returns exactly 6 values in this order
    action_outs = [action_status, pending_status, pending_box, confirm_btn, regen_btn, back_btn]

    # ---------- handlers (singleton re-fetched in EVERY handler) ----------

    def _get_state(action_msg: str = ""):
        """Build the 6-tuple matching action_outs, reading live review state."""
        rm = get_review_manager()
        if rm.is_pending:
            return (action_msg,
                    f"**Status:** ⏳ response from **{rm.speaker_name or 'NPC'}** is held for review.",
                    rm.pending_text,
                    gr.update(interactive=True), gr.update(interactive=True), gr.update(interactive=True))
        return (action_msg,
                "**Status:** no response is currently waiting for review.",
                "",
                gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False))

    def _on_toggle(v):
        _persist("response_review_enabled", bool(v))
        return f"Response review is now **{'ON — responses will be held' if v else 'OFF — straight to TTS'}**."

    def _make_key_handler(identifier: str, label: str):
        def handler(v):
            key = (v or "").strip().lower()
            if not key or len(key) > 20:
                return f"⚠️ {label}: invalid key '{v}' (not saved)."
            _persist(identifier, key)
            return f"✅ {label} set to `{key}`."
        return handler

    def _on_refresh():
        return _get_state("")

    def _on_confirm(edited_text: str):
        edited = edited_text if edited_text and edited_text.strip() else None
        if get_review_manager().confirm(edited_text=edited):
            return _get_state("✅ Confirmed — voicelines are being generated now.")
        return _get_state("⚠️ Nothing to confirm (already resolved or none pending).")

    def _on_regen():
        if get_review_manager().regenerate():
            return _get_state("🔄 Response deleted — regenerating...")
        return _get_state("⚠️ Nothing pending.")

    def _on_back():
        if get_review_manager().send_back_to_player():
            return _get_state("❌ Response deleted — it's your turn again in-game.")
        return _get_state("⚠️ Nothing pending.")

    # ---------- wiring ----------

    enabled_cb.change(_on_toggle, inputs=[enabled_cb], outputs=[toggle_status])
    confirm_key_tb.change(_make_key_handler("response_review_confirm_key", "Confirm key"), inputs=[confirm_key_tb], outputs=[keys_status])
    regen_key_tb.change(_make_key_handler("response_review_regen_key", "Regenerate key"), inputs=[regen_key_tb], outputs=[keys_status])
    back_key_tb.change(_make_key_handler("response_review_back_key", "Player-turn key"), inputs=[back_key_tb], outputs=[keys_status])

    refresh_btn.click(_on_refresh, outputs=action_outs)
    confirm_btn.click(_on_confirm, inputs=[pending_box], outputs=action_outs)
    regen_btn.click(_on_regen, outputs=action_outs)
    back_btn.click(_on_back, outputs=action_outs)
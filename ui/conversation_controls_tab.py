import logging
import gradio as gr


def create_conversation_controls_tab(config):
    def _get_value(identifier: str, fallback):
        try:
            return config.definitions.get_config_value_definition(
                identifier
            ).value
        except Exception:
            return fallback

    def _persist(identifier: str, value) -> None:
        try:
            config_value = config.definitions.get_config_value_definition(
                identifier
            )
            config_value.value = value
            try:
                config._ConfigLoader__write_config_state(config.definitions)
            except Exception:
                pass
            config.update_config_loader_with_changed_config_values()
        except Exception as e:
            logging.error(
                f"Conversation Controls: failed to save '{identifier}': {e}"
            )

    gr.Markdown(
        "### 🎛️ Conversation Controls\n"
        "All toggles are read live and can be changed during a conversation.\n\n"
        "**Interrupt** stops LLM/TTS generation and discards unplayed lines. "
        "The voiceline already playing in-game finishes naturally. Only the "
        "played speech and its attached third-person narrations remain in history.\n\n"
        "**Manual playback** sends no next line automatically. Use Next to "
        "advance and Previous to rewind/replay. Responding early discards the "
        "unplayed remainder. Rewinding also rewinds later narrations.\n\n"
        "**Drop Last Sentences** removes trailing spoken filler before TTS and "
        "history. In multi-NPC responses it applies only to the final speaker. "
        "At least one spoken sentence is kept."
    )

    gr.Markdown("#### Interrupt")
    with gr.Row():
        interrupt_enabled = gr.Checkbox(
            label="Enable interrupt hotkey",
            value=bool(_get_value("interrupt_hotkey_enabled", True)),
        )
        interrupt_key = gr.Textbox(
            label="Interrupt hotkey",
            value=str(_get_value("interrupt_hotkey", "x")),
            max_lines=1,
        )

    gr.Markdown("#### Manual playback")
    with gr.Row():
        manual_enabled = gr.Checkbox(
            label="Enable manual line playback",
            value=bool(_get_value("manual_playback_enabled", False)),
        )
        next_key = gr.Textbox(
            label="Next-line hotkey",
            value=str(_get_value("manual_next_line_key", "n")),
            max_lines=1,
        )
        previous_key = gr.Textbox(
            label="Previous-line hotkey",
            value=str(_get_value("manual_previous_line_key", "b")),
            max_lines=1,
        )

    gr.Markdown("#### Drop Last Sentences")
    with gr.Row():
        drop_enabled = gr.Checkbox(
            label="Enable dropping trailing spoken sentences",
            value=bool(_get_value("drop_last_sentences_enabled", False)),
        )
        drop_count = gr.Number(
            label="Sentences to drop (0 also disables)",
            value=int(_get_value("drop_last_sentences_count", 1)),
            minimum=0,
            maximum=999,
            precision=0,
        )

    status = gr.Markdown("")

    def _save_toggle(identifier: str, label: str):
        def handler(value):
            _persist(identifier, bool(value))
            return f"{label}: **{'ON' if value else 'OFF'}**."
        return handler

    def _save_key(identifier: str, label: str):
        def handler(value):
            key = (value or "").strip().lower()
            if not key or len(key) > 20:
                return f"⚠️ {label}: invalid key `{value}`; not saved."
            _persist(identifier, key)
            return f"✅ {label} set to `{key}`."
        return handler

    def _save_drop_count(value):
        try:
            count = max(0, min(999, int(value)))
        except Exception:
            return "⚠️ Drop count must be an integer from 0 to 999."
        _persist("drop_last_sentences_count", count)
        return f"✅ Drop Last Sentences count set to **{count}**."

    interrupt_enabled.change(
        _save_toggle("interrupt_hotkey_enabled", "Interrupt hotkey"),
        inputs=[interrupt_enabled],
        outputs=[status],
    )
    manual_enabled.change(
        _save_toggle("manual_playback_enabled", "Manual playback"),
        inputs=[manual_enabled],
        outputs=[status],
    )
    drop_enabled.change(
        _save_toggle(
            "drop_last_sentences_enabled", "Drop Last Sentences"
        ),
        inputs=[drop_enabled],
        outputs=[status],
    )

    interrupt_key.change(
        _save_key("interrupt_hotkey", "Interrupt hotkey"),
        inputs=[interrupt_key],
        outputs=[status],
    )
    next_key.change(
        _save_key("manual_next_line_key", "Next-line hotkey"),
        inputs=[next_key],
        outputs=[status],
    )
    previous_key.change(
        _save_key("manual_previous_line_key", "Previous-line hotkey"),
        inputs=[previous_key],
        outputs=[status],
    )
    drop_count.change(
        _save_drop_count,
        inputs=[drop_count],
        outputs=[status],
    )

    gr.Markdown(
        "Hotkeys use `keyboard`-library key names and only fire while the "
        "Skyrim/Fallout window is focused. Avoid assigning the same key to "
        "multiple controls or to an existing game/mod hotkey."
    )
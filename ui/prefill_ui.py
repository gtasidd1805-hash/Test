"""
src/ui/prefill_ui.py — Assistant Prefill settings tab for Mantella.

Two independently-toggleable prefills appended as the final assistant message
of every API call (Moonshot "partial mode"). Never saved to conversation history.
Includes a switch for the reasoning field name (reasoning_content vs reasoning).
"""

import json
import gradio as gr

from src.llm.prefill_manager import save_prefill_config, load_prefill_config

FIELD_LABELS = {
    "reasoning_content": "reasoning_content (Moonshot / Kimi / Hapuppy / DeepSeek)",
    "reasoning": "reasoning (OpenRouter-style)",
}
FIELD_VALUES = {v: k for k, v in FIELD_LABELS.items()}


def create_prefill_tab():
    gr.Markdown(
        "### 🧠 Assistant Prefill (Partial Mode)\n"
        "Appends a **partial assistant message** as the *final* message of every API call. "
        "The LLM **continues** from it instead of starting fresh. "
        "It is **never saved** to conversation history — it only exists inside that single request.\n\n"
        "**Mix and match:**\n"
        "- **Reasoning prefill only** → model continues its chain-of-thought from your text, "
        "then writes its own answer (Kimi / Moonshot thinking models).\n"
        "- **Content prefill only** → classic prefill; the model continues the reply text. "
        "⚠️ Your prefilled text is *not* repeated in the response — the game only shows "
        "the continuation.\n"
        "- **Both** → reasoning is treated as 'already thought', and the model continues "
        "the answer from your content.\n\n"
        "⚠️ `partial: true` is a Moonshot-specific flag. Providers that don't support it "
        "will ignore it or reject the request — disable prefills if you see 400 errors."
    )

    cfg = load_prefill_config()

    # ── Reasoning prefill ──
    with gr.Accordion("💭 Reasoning Prefill", open=True):
        reasoning_enabled_cb = gr.Checkbox(
            label="✅ Enable reasoning prefill",
            value=cfg.get("reasoning_enabled", False),
            info="Continues the model's thinking from your text. Only works on reasoning models (e.g. Kimi thinking).",
        )
        reasoning_field_radio = gr.Radio(
            choices=list(FIELD_LABELS.values()),
            value=FIELD_LABELS.get(cfg.get("reasoning_field", "reasoning_content"),
                                   FIELD_LABELS["reasoning_content"]),
            label="Reasoning field name",
            info=("Which JSON field carries the reasoning text. "
                  "Use 'reasoning_content' for Moonshot/Kimi/Hapuppy/DeepSeek; "
                  "'reasoning' for OpenRouter-style gateways. If unsure, leave the default."),
        )
        reasoning_box = gr.Textbox(
            label="Reasoning text (no <think> tags needed)",
            value=cfg.get("reasoning_content", ""),
            lines=6, max_lines=25, interactive=True,
            placeholder="e.g. I should continue the scene in character, staying true to my persona and the established facts...",
        )

    # ── Content prefill ──
    with gr.Accordion("💬 Content Prefill (content)", open=True):
        content_enabled_cb = gr.Checkbox(
            label="✅ Enable content prefill",
            value=cfg.get("content_enabled", False),
            info="The model continues its reply directly after this text.",
        )
        content_box = gr.Textbox(
            label="Content prefill (sent as content)",
            value=cfg.get("content", ""),
            lines=6, max_lines=25, interactive=True,
            placeholder="e.g. [Happy] *smiles warmly* ",
        )

    with gr.Row():
        save_btn = gr.Button("💾 Save Prefill Settings", variant="primary")
        preview_btn = gr.Button("🔍 Preview final message JSON", variant="secondary")

    status_md = gr.Markdown("")
    preview_box = gr.Code(label="Exact message that will be appended to every request", language="json", interactive=False)

    def on_save(r_en, r_field_label, r_txt, c_en, c_txt):
        r_field = FIELD_VALUES.get(r_field_label, "reasoning_content")
        ok = save_prefill_config(r_en, r_txt, r_field, c_en, c_txt)
        if ok:
            parts = []
            if r_en and r_txt.strip():
                parts.append(f"reasoning (as '{r_field}')")
            if c_en and c_txt.strip():
                parts.append("content")
            active = " + ".join(parts) if parts else "nothing active"
            return f"✅ Saved. Active prefill: **{active}**."
        return "❌ Failed to save. Check logs."

    def on_preview(r_en, r_field_label, r_txt, c_en, c_txt):
        r_field = FIELD_VALUES.get(r_field_label, "reasoning_content")
        reasoning_on = r_en and r_txt.strip()
        content_on = c_en and c_txt.strip()
        if not reasoning_on and not content_on:
            return "// Nothing enabled — no prefill message will be appended."
        msg = {"role": "assistant"}
        if reasoning_on:
            msg[r_field] = r_txt
            msg["content"] = c_txt if content_on else ""
        else:
            msg["content"] = c_txt
        msg["partial"] = True
        return json.dumps(msg, ensure_ascii=False, indent=2)

    save_btn.click(
        on_save,
        inputs=[reasoning_enabled_cb, reasoning_field_radio, reasoning_box,
                content_enabled_cb, content_box],
        outputs=[status_md],
    )
    preview_btn.click(
        on_preview,
        inputs=[reasoning_enabled_cb, reasoning_field_radio, reasoning_box,
                content_enabled_cb, content_box],
        outputs=[preview_box],
    )
"""
src/ui/conversation_editor.py — Live Conversation Editor + Summarizer for Mantella

Edit the active conversation_history on-the-fly while preserving
LLM prompt caching. All edits are IN-PLACE: the Message objects stay
at their original positions in the list so every message before the
edited one remains byte-identical to the API → cache hit.

Supports:
  • Edit any player or NPC message (fix typos, rewrite responses)
  • Delete individual messages
  • Delete last NPC response (then re-speak in-game for a new reply)
  • Undo last exchange (remove Player + NPC pair, redo the turn)
  • Export full conversation as text for debugging
  • **Summarize** a range of messages via LLM, replacing them with a
    compact summary while preserving prompt cache for all prior messages
  • **Prefix Messages** — up to 3 ephemeral messages (any role, selectable
    position) injected into every LLM call (never saved to history)
"""

import html as html_module
import logging
import gradio as gr

from src.llm.messages import (
    Message, SystemMessage, UserMessage, AssistantMessage,
    join_message, leave_message, ImageMessage, ImageDescriptionMessage,
)
from src.llm.prefix_manager import (
    load_prefix_config, save_prefix_config, build_prefix_messages,
    NUM_SLOTS,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════════

SUMMARY_MARKER = "[Summary of previous conversation]"

DEFAULT_SUMMARY_PROMPT = """\
Summarize the conversation above concisely but thoroughly. Your summary should preserve:
- Key plot points, events, and decisions made
- Important character details, relationships, and emotional states
- Any commitments, promises, or plans discussed
- Relevant world-building details, locations, and items mentioned
- The general tone and progression of the interaction

Write the summary as coherent narrative paragraphs in past tense. \
Be specific about who said or did what. Do not use bullet points or meta-commentary."""

PREFIX_ROLE_CHOICES = ["system", "developer", "user", "assistant"]

PREFIX_POSITION_LABELS = {
    "after_last_user": "After last user message (default)",
    "before_last_user": "Before last user message",
    "after_system": "Right after system prompt",
}
PREFIX_POSITION_VALUES = {v: k for k, v in PREFIX_POSITION_LABELS.items()}


# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers — reach into the live conversation without storing stale references
# ═══════════════════════════════════════════════════════════════════════════════

def _get_game_manager():
    try:
        from src.ui import settings_ui_constructor as sui
        return getattr(sui, '_game_manager_ref', None)
    except Exception:
        return None


def _get_talk():
    gm = _get_game_manager()
    return getattr(gm, '_GameStateManager__talk', None) if gm else None


def _get_message_thread():
    talk = _get_talk()
    return getattr(talk, '_Conversation__messages', None) if talk else None


def _get_raw_messages() -> list:
    """Return the *actual* list backing the live conversation.
    Every element is a Message subclass that the LLM client reads directly,
    so in-place edits are seen on the very next API call.
    """
    mt = _get_message_thread()
    return getattr(mt, '_message_thread__messages', []) if mt else []


# ═══════════════════════════════════════════════════════════════════════════════
#  Summary helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _is_summary_message(msg: Message) -> bool:
    """Check if a message is a conversation summary inserted by the summarizer."""
    if not isinstance(msg, SystemMessage):
        return False
    content = msg.get_formatted_content() or ""
    return content.startswith(SUMMARY_MARKER)


def _find_summary_indices(msgs: list) -> list:
    """Return indices of all summary messages in the list."""
    return [i for i, m in enumerate(msgs) if _is_summary_message(m)]


def _resolve_llm_endpoint(api_name: str) -> str:
    """Map service names to base URLs (mirrors ClientBase.__get_endpoint)."""
    cleaned = api_name.strip().lower().replace(' ', '')
    mapping = {
        'openai': 'https://api.openai.com/v1',
        'openrouter': 'https://openrouter.ai/api/v1',
        'nanogpt': 'https://nano-gpt.com/api/v1',
        'hapuppy': 'https://beta.hapuppy.com/v1',
        'kobold': 'http://127.0.0.1:5001/v1',
        'koboldcpp': 'http://127.0.0.1:5001/v1',
        'textgenwebui': 'http://127.0.0.1:5000/v1',
        'text-gen-web-ui': 'http://127.0.0.1:5000/v1',
        'textgenerationwebui': 'http://127.0.0.1:5000/v1',
        'text-generation-web-ui': 'http://127.0.0.1:5000/v1',
    }
    return mapping.get(cleaned, api_name)


# ═══════════════════════════════════════════════════════════════════════════════
#  Message introspection
# ═══════════════════════════════════════════════════════════════════════════════

def _role_info(msg: Message) -> tuple:
    """Return (icon, label, css_suffix) for any message type."""
    if isinstance(msg, SystemMessage):
        if _is_summary_message(msg):
            return ("📋", "Summary", "ced-summary")
        return ("🔧", "System", "ced-system")
    if isinstance(msg, UserMessage):
        name = getattr(msg, '_UserMessage__player_character_name', '')
        label = f"Player ({name})" if name else "Player"
        return ("🧑", label, "ced-user")
    if isinstance(msg, AssistantMessage):
        return ("🤖", "NPC", "ced-npc")
    if isinstance(msg, join_message):
        char = getattr(msg, 'character', None)
        n = char.name if char else "?"
        return ("➡️", f"{n} joined", "ced-join")
    if isinstance(msg, leave_message):
        char = getattr(msg, 'character', None)
        n = char.name if char else "?"
        return ("⬅️", f"{n} left", "ced-leave")
    if isinstance(msg, (ImageMessage, ImageDescriptionMessage)):
        return ("🖼️", "Image", "ced-image")
    return ("❓", "Other", "ced-other")


def _is_editable(msg: Message) -> bool:
    """Only user and assistant messages (non-system-generated) + summary messages."""
    if isinstance(msg, SystemMessage):
        return _is_summary_message(msg)
    return isinstance(msg, (UserMessage, AssistantMessage)) and not msg.is_system_generated_message


def _is_deletable(msg: Message) -> bool:
    if isinstance(msg, SystemMessage):
        return _is_summary_message(msg)
    if isinstance(msg, (join_message, leave_message)):
        return True
    if isinstance(msg, (UserMessage, AssistantMessage)):
        return not msg.is_system_generated_message
    return False


def _get_edit_text(msg: Message) -> str:
    """Text loaded into the editor when a message is selected."""
    if isinstance(msg, UserMessage):
        return msg.text
    if isinstance(msg, AssistantMessage):
        return msg.get_formatted_content()
    return msg.get_formatted_content()


def _apply_edit_inplace(msg: Message, new_text: str) -> None:
    """Modify *msg* **in-place** so every prior message in the thread stays
    byte-identical → LLM prompt cache is preserved up to this point.
    """
    if isinstance(msg, AssistantMessage):
        msg.text = new_text
        msg._raw_text_override = new_text
    elif isinstance(msg, UserMessage):
        msg.text = new_text
    else:
        msg.text = new_text


# ═══════════════════════════════════════════════════════════════════════════════
#  HTML renderer for the message display panel
# ═══════════════════════════════════════════════════════════════════════════════

_CSS_BLOCK = """
<style>
.ced-wrap{max-height:550px;overflow-y:auto;padding:6px 2px;scrollbar-width:thin}
.ced-m{margin:3px 0;padding:7px 10px;border-radius:6px;font-size:.88em;
       line-height:1.45;border-left:4px solid transparent;transition:filter .15s}
.ced-m:hover{filter:brightness(1.15)}
.ced-system  {background:#1a1a2e;border-left-color:#818cf8;color:#c7d2fe}
.ced-user    {background:#14291a;border-left-color:#22c55e;color:#bbf7d0}
.ced-npc     {background:#291414;border-left-color:#ef4444;color:#fecaca}
.ced-join    {background:#142929;border-left-color:#06b6d4;color:#a5f3fc;font-style:italic}
.ced-leave   {background:#29291a;border-left-color:#eab308;color:#fef08a;font-style:italic}
.ced-image   {background:#26142e;border-left-color:#a855f7;color:#e9d5ff}
.ced-summary {background:#1a2929;border-left-color:#14b8a6;color:#ccfbf1}
.ced-other   {background:#222;border-left-color:#666;color:#bbb}
.ced-i{display:inline-block;min-width:22px;text-align:center;
       background:rgba(255,255,255,.1);border-radius:4px;padding:0 5px;
       margin-right:6px;font-weight:700;font-size:.78em}
.ced-r{font-weight:700;margin-right:6px}
.ced-b span{font-size:.68em;background:rgba(255,255,255,.13);padding:1px 5px;
            border-radius:3px;margin-left:5px}
.ced-c{white-space:pre-wrap;word-break:break-word;margin-top:3px;
       max-height:200px;overflow-y:auto}
</style>
"""


def _build_html(messages: list) -> str:
    if not messages:
        return ("<div style='padding:20px;text-align:center;color:#888'>"
                "<em>No active conversation — talk to an NPC in-game first.</em></div>")

    parts = [_CSS_BLOCK, '<div class="ced-wrap">']
    for i, msg in enumerate(messages):
        icon, label, css = _role_info(msg)
        raw = msg.get_formatted_content() or ""
        safe = html_module.escape(raw)
        if isinstance(msg, SystemMessage) and not _is_summary_message(msg) and len(safe) > 400:
            safe = safe[:400] + "\n… [select to view full text]"

        badges = ""
        if msg.is_system_generated_message and not isinstance(msg, SystemMessage):
            badges += "<span>auto</span>"
        if _is_editable(msg):
            badges += "<span>✏️ editable</span>"
        if _is_deletable(msg):
            badges += "<span>🗑️</span>"

        parts.append(
            f'<div class="ced-m {css}">'
            f'<div><span class="ced-i">{i}</span>'
            f'<span class="ced-r">{icon} {label}</span>'
            f'<span class="ced-b">{badges}</span></div>'
            f'<div class="ced-c">{safe}</div></div>'
        )
    parts.append("</div>")
    return "".join(parts)


def _build_choices(messages: list) -> list:
    choices = []
    for i, msg in enumerate(messages):
        icon, label, _ = _role_info(msg)
        preview = (msg.get_formatted_content() or "")[:50].replace("\n", " ").strip()
        marks = ""
        if _is_editable(msg):  marks += " ✏️"
        if _is_deletable(msg): marks += " 🗑️"
        choices.append(f"[{i}] {icon} {label}{marks} — {preview}")
    return choices


def _parse_index(choice) -> int:
    """Extract the numeric index from a dropdown value like '[3] 🤖 NPC …'
    Returns -1 on failure.
    """
    if not choice:
        return -1
    try:
        return int(choice.split("]")[0].strip("["))
    except (ValueError, IndexError):
        return -1


# ═══════════════════════════════════════════════════════════════════════════════
#  Public: Gradio tab builder — call inside  with gr.Tab("…"):
# ═══════════════════════════════════════════════════════════════════════════════

def create_conversation_editor_tab(config=None):
    """Create all Gradio components and wire their events.

    Args:
        config: Optional ConfigLoader instance. Required for the
                Conversation Summarizer (LLM calls + message creation).
                Pass ``self._config`` from StartUI.
    """

    gr.Markdown(
        "### 📝 Live Conversation Editor\n"
        "View and edit the active NPC conversation **in-place**. "
        "Edits preserve the LLM prompt cache — only the edited message "
        "(and those after it) cost new tokens on the next request.\n\n"
        "**Quick guide:**\n"
        "- **Fix a typo** → select the message, edit, click *Save Edit*.\n"
        "- **Change an NPC reply** → select it and edit directly, **or** delete it "
        "and re-speak your line in-game to get a fresh response.\n"
        "- **Undo a turn** → *Undo Last Exchange* removes the last Player + NPC pair.\n"
        "- **Summarize** → Open *Conversation Summarizer* below to compress earlier messages.\n"
        "- **⚠️ Refresh** before editing if the conversation moved on since you last loaded."
    )

    # ── Layout ──
    with gr.Row():
        with gr.Column(min_width=120):
            refresh_btn = gr.Button("🔄 Refresh", variant="secondary")
        with gr.Column():
            msg_count_md = gr.Markdown("Messages: —")

    msg_display = gr.HTML(
        value="<div style='padding:16px;color:#888'>"
              "<em>Click <b>Refresh</b> to load the conversation.</em></div>"
    )

    msg_selector = gr.Dropdown(
        choices=[], label="Select a message to view / edit",
        interactive=True, allow_custom_value=False,
    )

    edit_info_md = gr.Markdown("")

    edit_box = gr.Textbox(
        label="Message content (edit below, then Save)",
        lines=8, max_lines=30,
        placeholder="Select a message above to begin editing…",
        interactive=True,
    )

    with gr.Row():
        save_btn   = gr.Button("💾 Save Edit",       variant="primary", interactive=False)
        delete_btn = gr.Button("🗑️ Delete Selected", variant="stop",    interactive=False)

    with gr.Row():
        del_last_npc_btn  = gr.Button("Delete Last NPC Response", variant="secondary")
        undo_exchange_btn = gr.Button("↩ Undo Last Exchange",     variant="secondary")

    status_md = gr.Markdown("")

    with gr.Accordion("Export / Debug", open=False):
        gr.Markdown("Dump the entire live conversation as plain text for debugging or sharing.")
        export_box = gr.Textbox(label="Full conversation (read-only)", lines=14,
                                max_lines=50, interactive=False)
        export_btn = gr.Button("📋 Export as text", variant="secondary")

    # ── Output groups ──
    refresh_outs = [msg_display, msg_selector, edit_box, edit_info_md,
                    msg_count_md, save_btn, delete_btn, status_md]
    select_outs  = [edit_box, edit_info_md, save_btn, delete_btn, status_md]
    save_outs    = [status_md, msg_display]
    mutate_outs  = [status_md, msg_display, msg_selector, edit_box, edit_info_md,
                    msg_count_md, save_btn, delete_btn]

    # ── Shared helpers ──
    def _count_label(msgs):
        n = len(msgs)
        return f"**Messages: {n}**" if n else "Messages: — *(no conversation)*"

    def _mutate_return(status_text, msgs=None):
        """Build the 8-tuple matching mutate_outs after a list mutation."""
        if msgs is None:
            msgs = _get_raw_messages()
        return (
            status_text,
            _build_html(msgs),
            gr.update(choices=_build_choices(msgs), value=None),
            "",   # edit_box
            "",   # edit_info
            _count_label(msgs),
            gr.update(interactive=False),   # save_btn
            gr.update(interactive=False),   # delete_btn
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  Editor callbacks
    # ══════════════════════════════════════════════════════════════════════════

    def on_refresh():
        msgs  = _get_raw_messages()
        html  = _build_html(msgs)
        ch    = _build_choices(msgs)
        count = _count_label(msgs)
        return (
            html,
            gr.update(choices=ch, value=None),
            "",   # edit_box
            "",   # edit_info
            count,
            gr.update(interactive=False),   # save_btn
            gr.update(interactive=False),   # delete_btn
            "",   # status
        )

    def on_select(choice):
        idx  = _parse_index(choice)
        msgs = _get_raw_messages()
        if idx < 0 or idx >= len(msgs):
            return (
                "",
                "",
                gr.update(interactive=False),
                gr.update(interactive=False),
                "",
            )
        msg = msgs[idx]
        icon, label, _ = _role_info(msg)
        text = _get_edit_text(msg)
        can_edit = _is_editable(msg)
        can_del  = _is_deletable(msg)

        if isinstance(msg, UserMessage) and can_edit:
            event_count = getattr(msg, '_UserMessage__ingame_events', [])
            n_events = len(event_count) if event_count else 0
            info = (f"**[{idx}] {icon} {label}**  —  editing dialogue text only. "
                    f"In-game events ({n_events}) and player-name prefix are preserved automatically.")
        elif isinstance(msg, AssistantMessage) and can_edit:
            info = (f"**[{idx}] {icon} {label}**  —  editing full NPC response "
                    f"(including character names and narration markers).")
        elif _is_summary_message(msg):
            info = (f"**[{idx}] {icon} {label}**  —  editing conversation summary. "
                    f"The `{SUMMARY_MARKER}` prefix identifies this as a summary.")
        elif isinstance(msg, SystemMessage):
            info = f"**[{idx}] {icon} {label}**  —  system prompt *(read-only)*."
        elif not can_edit:
            info = f"**[{idx}] {icon} {label}**  —  *(read-only)*"
        else:
            info = f"**[{idx}] {icon} {label}**"

        return (
            text,
            info,
            gr.update(interactive=can_edit),
            gr.update(interactive=can_del),
            "",
        )

    def on_save(choice, new_text):
        idx  = _parse_index(choice)
        msgs = _get_raw_messages()
        if idx < 0 or idx >= len(msgs):
            return "⚠️ No valid message selected.", _build_html(msgs)
        msg = msgs[idx]
        if not _is_editable(msg):
            return "⚠️ This message is read-only.", _build_html(msgs)

        _apply_edit_inplace(msg, new_text)

        icon, label, _ = _role_info(msg)
        logger.info(f"Conversation Editor: edited [{idx}] {label} in-place ({len(new_text)} chars)")

        if idx > 0:
            cache_note = f"messages `[0]`–`[{idx - 1}]`"
        else:
            cache_note = "the system prompt"
        return (
            f"✅ Saved **[{idx}] {icon} {label}**. "
            f"LLM prompt cache preserved for {cache_note}.",
            _build_html(msgs),
        )

    def on_delete(choice):
        idx  = _parse_index(choice)
        msgs = _get_raw_messages()
        if idx < 0 or idx >= len(msgs):
            return _mutate_return("⚠️ No valid message selected.")
        msg = msgs[idx]
        if not _is_deletable(msg):
            return _mutate_return("⚠️ Cannot delete this message.")
        icon, label, _ = _role_info(msg)
        msgs.pop(idx)
        logger.info(f"Conversation Editor: deleted [{idx}] {label}")
        return _mutate_return(f"✅ Deleted **[{idx}] {icon} {label}**.", msgs)

    def on_del_last_npc():
        msgs = _get_raw_messages()
        for i in range(len(msgs) - 1, -1, -1):
            if isinstance(msgs[i], AssistantMessage) and not msgs[i].is_system_generated_message:
                icon, label, _ = _role_info(msgs[i])
                msgs.pop(i)
                logger.info(f"Conversation Editor: deleted last NPC response [{i}]")
                return _mutate_return(
                    f"✅ Deleted last NPC response **[{i}]**. "
                    f"Re-send your line in-game to get a fresh reply.", msgs)
        return _mutate_return("⚠️ No NPC response found to delete.")

    def on_undo_exchange():
        msgs = _get_raw_messages()
        removed = []
        for i in range(len(msgs) - 1, -1, -1):
            if isinstance(msgs[i], AssistantMessage) and not msgs[i].is_system_generated_message:
                removed.append(f"NPC [{i}]")
                msgs.pop(i)
                break
        for i in range(len(msgs) - 1, -1, -1):
            if isinstance(msgs[i], UserMessage) and not msgs[i].is_system_generated_message:
                removed.append(f"Player [{i}]")
                msgs.pop(i)
                break
        if not removed:
            return _mutate_return("⚠️ No exchange found to undo.")
        logger.info(f"Conversation Editor: undid exchange — removed {', '.join(removed)}")
        return _mutate_return(
            f"✅ Removed {', '.join(removed)}. Speak in-game to redo the turn.", msgs)

    def on_export():
        msgs = _get_raw_messages()
        if not msgs:
            return "No active conversation."
        lines = []
        for i, msg in enumerate(msgs):
            icon, label, _ = _role_info(msg)
            content = msg.get_formatted_content() or ""
            lines.append(f"--- [{i}] {icon} {label} ---\n{content}")
        return "\n\n".join(lines)

    # ── Wire editor events ──
    refresh_btn.click(on_refresh, outputs=refresh_outs)
    msg_selector.change(on_select, inputs=[msg_selector], outputs=select_outs)
    save_btn.click(on_save, inputs=[msg_selector, edit_box], outputs=save_outs)
    delete_btn.click(on_delete, inputs=[msg_selector], outputs=mutate_outs)
    del_last_npc_btn.click(on_del_last_npc, outputs=mutate_outs)
    undo_exchange_btn.click(on_undo_exchange, outputs=mutate_outs)
    export_btn.click(on_export, outputs=[export_box])

    # ══════════════════════════════════════════════════════════════════════════
    #  Response Prefix Messages (up to 3 configurable slots)
    # ══════════════════════════════════════════════════════════════════════════

    with gr.Accordion("🏷️ Response Prefix Messages", open=True):
        gr.Markdown(
            "### Inject Ephemeral Messages Into Every LLM Call\n"
            "Up to **3 configurable messages** injected into every API request. "
            "They are **never saved** to conversation history — each request rebuilds "
            "them from these settings, and the history stays clean.\n\n"
            "Each slot has its own:\n"
            "- **Role** — `system`, `developer` (newer OpenAI models), `user`, or `assistant` "
            "(assistant = the model treats it as its own previous words).\n"
            "- **Position** — where in the request the message lands:\n"
            "  - *After last user message (default)* — strongest steering effect; lands "
            "right before the assistant prefill (if one is enabled, the prefill is still final).\n"
            "  - *Before last user message* — safer for `assistant`-role slots on strict providers.\n"
            "  - *Right after system prompt* — behaves like extra system instructions.\n\n"
            "Slots sharing a position are inserted in slot order (1 → 2 → 3).\n\n"
            "⚠️ An `assistant`-role slot at *after last user message* creates a trailing "
            "assistant message — OpenAI-family providers may reject it (400). Use "
            "*before last user message* for assistant slots there."
        )

        # Load saved config on tab creation
        _current_prefix_cfg = load_prefix_config()
        _slots = list(_current_prefix_cfg.get("slots", []))
        while len(_slots) < NUM_SLOTS:
            _slots.append({"enabled": False, "role": "system",
                           "position": "after_last_user", "content": ""})

        slot_enabled_cbs, slot_role_dds, slot_pos_dds, slot_boxes = [], [], [], []

        for i in range(NUM_SLOTS):
            s = _slots[i]
            with gr.Group():
                gr.Markdown(f"#### Slot {i + 1}")
                with gr.Row():
                    en_cb = gr.Checkbox(
                        label=f"✅ Enable slot {i + 1}",
                        value=bool(s.get("enabled", False)),
                    )
                    role_dd = gr.Dropdown(
                        choices=PREFIX_ROLE_CHOICES,
                        value=s.get("role", "system"),
                        label="Role",
                        allow_custom_value=False,
                    )
                    pos_dd = gr.Dropdown(
                        choices=list(PREFIX_POSITION_LABELS.values()),
                        value=PREFIX_POSITION_LABELS.get(
                            s.get("position", "after_last_user"),
                            PREFIX_POSITION_LABELS["after_last_user"]),
                        label="Position",
                        allow_custom_value=False,
                    )
                box = gr.Textbox(
                    label=f"Slot {i + 1} message content",
                    value=s.get("content", ""),
                    lines=3, max_lines=15, interactive=True,
                    placeholder=(
                        "e.g. CRITICAL: You MUST begin your very next response with "
                        "exactly '[Happy] ' before any other text…"
                    ),
                )
            slot_enabled_cbs.append(en_cb)
            slot_role_dds.append(role_dd)
            slot_pos_dds.append(pos_dd)
            slot_boxes.append(box)

        with gr.Row():
            prefix_save_btn    = gr.Button("💾 Save Prefix Settings", variant="primary")
            prefix_preview_btn = gr.Button("🔍 Preview request layout", variant="secondary")

        prefix_status_md  = gr.Markdown("")
        prefix_preview_box = gr.Code(
            label="Simulated request layout (prefix messages marked with ⬅ SLOT n)",
            language="json", interactive=False)

        def _collect_slots(vals):
            """vals = [en1, role1, pos1, txt1, en2, role2, pos2, txt2, ...]"""
            slots = []
            for i in range(NUM_SLOTS):
                en, role, pos_label, txt = vals[i * 4:(i + 1) * 4]
                slots.append({
                    "enabled": bool(en),
                    "role": role if role in PREFIX_ROLE_CHOICES else "system",
                    "position": PREFIX_POSITION_VALUES.get(pos_label, "after_last_user"),
                    "content": txt or "",
                })
            return slots

        def on_save_prefix(*vals):
            slots = _collect_slots(vals)
            ok = save_prefix_config(slots)
            if ok:
                active = [f"slot {i+1} ({s['role']} @ {PREFIX_POSITION_LABELS[s['position']]})"
                          for i, s in enumerate(slots)
                          if s["enabled"] and s["content"].strip()]
                if active:
                    return "✅ Saved. Active: **" + "**, **".join(active) + "**."
                return "Saved. All slots are **OFF** or empty — nothing will be injected."
            return "❌ Failed to save. Check logs."

        def on_preview_prefix(*vals):
            import json as _json
            slots = _collect_slots(vals)
            fake_history = [
                {"role": "system", "content": "<Mantella system prompt>"},
                {"role": "user", "content": "<earlier player line>"},
                {"role": "assistant", "content": "<earlier NPC reply>"},
                {"role": "user", "content": "<latest player line>"},
            ]
            # Mark injected messages for visibility
            marked = []
            for i, s in enumerate(slots):
                if s["enabled"] and s["content"].strip():
                    marked.append({
                        "enabled": True, "role": s["role"], "position": s["position"],
                        "content": s["content"] + f"   ⬅ SLOT {i + 1}",
                    })
                else:
                    marked.append(s)
            result = build_prefix_messages(fake_history, slots=marked)
            result.append({"role": "assistant",
                           "content": "<assistant prefill from Assistant Prefill tab, if enabled — always final>",
                           "partial": True})
            return _json.dumps(result, ensure_ascii=False, indent=2)

        all_slot_inputs = []
        for i in range(NUM_SLOTS):
            all_slot_inputs += [slot_enabled_cbs[i], slot_role_dds[i],
                                slot_pos_dds[i], slot_boxes[i]]

        prefix_save_btn.click(
            on_save_prefix,
            inputs=all_slot_inputs,
            outputs=[prefix_status_md],
        )
        prefix_preview_btn.click(
            on_preview_prefix,
            inputs=all_slot_inputs,
            outputs=[prefix_preview_box],
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  Conversation Summarizer
    # ══════════════════════════════════════════════════════════════════════════

    with gr.Accordion("📋 Conversation Summarizer", open=False):
        gr.Markdown(
            "### Summarize Conversation\n"
            "Replace a range of messages with an AI-generated summary to reduce "
            "token costs while preserving context for future exchanges.\n\n"
            "**How caching saves you money:**\n"
            "- **Cache-optimized mode (default):** sends original message objects "
            "to the LLM — messages already in the API cache are reused at ≈1/10th cost, "
            "so you mostly pay for the summary instruction + output.\n"
            "- **Edited-text mode:** sends your manually edited preview text — "
            "no cache hit, but lets you clean up messages before summarizing.\n\n"
            "**Workflow:** Select range → Review messages → Generate summary → "
            "Review / edit → Accept & replace.\n\n"
            "⚠️ **Click Refresh (above) first** to ensure message indices are up-to-date."
        )

        # ── Summary Prompt ──
        with gr.Accordion("📝 Summary Prompt — customize how the LLM summarizes", open=True):
            summary_prompt_box = gr.Textbox(
                label="Summary instruction prompt",
                value=DEFAULT_SUMMARY_PROMPT,
                lines=8,
                max_lines=20,
                info=("This text is sent as the final user message to the LLM. "
                      "The conversation messages appear before it as context."),
            )
            sum_max_tokens = gr.Number(
                label="Max output tokens for summary",
                value=2000,
                precision=0,
                info="Maximum length of the generated summary.",
            )

        # ── Step 1: Range ──
        gr.Markdown("#### Step 1 — Select Message Range")
        with gr.Row():
            sum_start = gr.Number(
                label="Start index", value=1, precision=0,
                info="First message to summarize (0=system prompt, usually start at 1).",
            )
            sum_end = gr.Number(
                label="End index (exclusive)", value=50, precision=0,
                info="Message at this index is NOT included. Check message count above.",
            )
            load_review_btn = gr.Button("📋 Load Messages for Review", variant="secondary")

        # ── Step 2: Review ──
        gr.Markdown("#### Step 2 — Review & Edit Messages")
        review_box = gr.Textbox(
            label="Messages to summarize (editable — remove content you don't want before generating)",
            lines=15,
            max_lines=40,
            placeholder="Click 'Load Messages for Review' to populate this area.",
            interactive=True,
        )
        review_info = gr.Markdown("")

        # ── Step 3: Options ──
        gr.Markdown("#### Step 3 — Options")
        with gr.Row():
            cache_checkbox = gr.Checkbox(
                label="☑ Use original messages (cache-optimized)",
                value=True,
                info=("ON: sends original message objects for API cache hits "
                      "(edits in the preview above are ignored). "
                      "OFF: sends the edited preview text (no cache hit, but respects your edits)."),
            )
        with gr.Row():
            resum_mode = gr.Radio(
                choices=[
                    "Replace — merge old summary + new messages into one summary",
                    "Append — keep old summary, add new summary separately",
                ],
                value="Replace — merge old summary + new messages into one summary",
                label="Re-summarization Mode",
                info="Only relevant when the selected range contains an existing summary.",
            )

        # ── Step 4: Generate ──
        gr.Markdown("#### Step 4 — Generate & Review Summary")
        with gr.Row():
            gen_summary_btn   = gr.Button("🤖 Generate Summary", variant="primary")
            regen_summary_btn = gr.Button("🔄 Regenerate",       variant="secondary", interactive=False)

        summary_output_box = gr.Textbox(
            label="Generated summary (review / edit before accepting)",
            lines=12,
            max_lines=30,
            placeholder="Summary will appear here after generation…",
            interactive=True,
        )

        # ── Step 5: Accept ──
        with gr.Row():
            accept_summary_btn = gr.Button("✅ Accept & Replace Messages",
                                           variant="primary", interactive=False)
            cancel_summary_btn = gr.Button("❌ Cancel / Clear", variant="secondary")

        sum_status = gr.Markdown("")

        # ── Summarizer callbacks ──

        def on_load_review(start, end):
            msgs = _get_raw_messages()
            if not msgs:
                return "", "⚠️ No active conversation — talk to an NPC first."

            start = max(0, int(start))
            end   = min(len(msgs), int(end))

            if start >= end:
                return "", (f"⚠️ Invalid range `[{start}–{end})`. "
                            f"Total messages: **{len(msgs)}**. "
                            f"Make sure Start < End and both are within bounds.")

            lines = []
            for i in range(start, end):
                msg = msgs[i]
                icon, label, _ = _role_info(msg)
                content = msg.get_formatted_content() or ""
                lines.append(f"--- [{i}] {icon} {label} ---\n{content}")

            preview_text = "\n\n".join(lines)

            # Detect existing summaries in range
            summary_idxs = [i for i in range(start, end) if _is_summary_message(msgs[i])]
            summary_note = ""
            if summary_idxs:
                summary_note = (
                    f"\n\n⚠️ **Existing summary messages found at indices: {summary_idxs}**. "
                    f"Choose a Re-summarization Mode above."
                )

            count = end - start
            info = (f"Loaded **{count}** messages `[{start}–{end - 1}]` for review. "
                    f"Total in conversation: **{len(msgs)}**.{summary_note}")
            return preview_text, info

        def on_generate_summary(start, end, prompt, use_cache, preview_text,
                                resum_mode, max_tok):
            _fail = lambda msg: (
                msg, "", gr.update(interactive=False), gr.update(interactive=False)
            )
            if not config:
                return _fail("⚠️ Configuration not available. "
                             "Make sure the game is running.")

            msgs = _get_raw_messages()
            if not msgs:
                return _fail("⚠️ No active conversation.")

            start   = max(0, int(start))
            end     = min(len(msgs), int(end))
            max_tok = int(max_tok) if max_tok and int(max_tok) > 0 else 2000

            if start >= end:
                return _fail(f"⚠️ Invalid range `[{start}–{end})`.")
            if not prompt or not prompt.strip():
                return _fail("⚠️ Summary prompt is empty.")

            try:
                # ── Build the API message list ──
                openai_msgs = []

                if use_cache:
                    # Cache-optimized: send messages [0 : end] for maximum prefix
                    # cache hit, then append the summary instruction.
                    for i in range(0, end):
                        openai_msgs.append(msgs[i].get_openai_message())

                    # Maintain role alternation: if last message is 'user',
                    # insert a tiny assistant acknowledgment (after the cached
                    # prefix, so it doesn't break cache for messages before it).
                    if openai_msgs and openai_msgs[-1].get("role") == "user":
                        openai_msgs.append({
                            "role": "assistant",
                            "content": "Understood. I will summarize as requested."
                        })

                    # Build the final instruction
                    final_prompt = prompt.strip()
                    if start > 1:
                        final_prompt += (
                            f"\n\nNote: The first message is the system prompt "
                            f"(context only). Focus the summary on the conversation "
                            f"content that follows it."
                        )

                    openai_msgs.append({"role": "user", "content": final_prompt})
                else:
                    # Non-cache mode: use the (possibly edited) preview text
                    openai_msgs.append({
                        "role": "system",
                        "content": prompt.strip(),
                    })
                    openai_msgs.append({
                        "role": "user",
                        "content": (
                            "Here is the conversation to summarize:\n\n"
                            f"{preview_text}"
                        ),
                    })

                # ── Resolve API settings from main conversation config ──
                service  = config.llm_api
                model    = config.llm
                base_url = _resolve_llm_endpoint(service)

                from src.llm.key_file_resolver import key_file_resolver
                secret_key_files = key_file_resolver.get_key_files_for_service(
                    service, 'GPT_SECRET_KEY.txt')
                from src.llm.client_base import ClientBase
                secret_key = ClientBase._get_api_key(secret_key_files,
                                                     show_error=False)

                headers = {
                    "HTTP-Referer": "https://art-from-the-machine.github.io/Mantella/",
                    "X-Title": "Mantella",
                }

                # Apply Sonnet/prompt-caching connector (same as main convo)
                try:
                    from src.llm.sonnet_cache_connector import SonnetCacheConnector
                    sonnet_enabled = getattr(
                        config, 'sonnet_prompt_caching_enabled', False)
                    sonnet = SonnetCacheConnector(sonnet_enabled)
                    if sonnet.is_applicable(base_url, model):
                        headers = sonnet.augment_headers(headers)
                        openai_msgs = sonnet.transform_messages(openai_msgs)
                except Exception as e:
                    logger.debug(
                        f"Summarizer: Sonnet cache connector skipped: {e}")

                # ── Send request ──
                from openai import OpenAI
                client = OpenAI(
                    api_key=secret_key or 'abc123',
                    base_url=base_url,
                    default_headers=headers,
                )

                logger.info(
                    f"Summarizer: Requesting summary from {service}/{model} "
                    f"({len(openai_msgs)} messages, max_tokens={max_tok}, "
                    f"cache_mode={use_cache})")

                response = client.chat.completions.create(
                    model=model,
                    messages=openai_msgs,
                    max_tokens=max_tok,
                )
                client.close()

                if (not response or not response.choices
                        or not response.choices[0].message.content):
                    return _fail("⚠️ LLM returned an empty response.")

                summary_text = response.choices[0].message.content.strip()

                # ── Build status with usage info ──
                usage = getattr(response, 'usage', None)
                if usage:
                    prompt_tok  = getattr(usage, 'prompt_tokens', '?')
                    comp_tok    = getattr(usage, 'completion_tokens', '?')
                    cache_info  = ""
                    # OpenRouter / Anthropic may expose cached token count
                    details = getattr(usage, 'prompt_tokens_details', None)
                    if details:
                        cached = getattr(details, 'cached_tokens', None)
                        if cached is not None:
                            cache_info = f" (**{cached}** cached)"
                    status_msg = (
                        f"✅ Summary generated ({len(summary_text)} chars). "
                        f"Tokens: **{prompt_tok}** input{cache_info}, "
                        f"**{comp_tok}** output. "
                        f"Review below, then **Accept** or **Regenerate**."
                    )
                else:
                    status_msg = (
                        f"✅ Summary generated ({len(summary_text)} chars). "
                        f"Review below, then Accept or Regenerate."
                    )

                return (
                    status_msg,
                    summary_text,
                    gr.update(interactive=True),   # accept_btn
                    gr.update(interactive=True),   # regen_btn
                )

            except Exception as e:
                logger.error(f"Summarizer: generation failed: {e}")
                return _fail(f"❌ Error: {e}")

        def on_accept_summary(start, end, summary_text, resum_mode):
            msgs = _get_raw_messages()
            if not msgs:
                return _mutate_return("⚠️ No active conversation.")

            start = max(0, int(start))
            end   = min(len(msgs), int(end))

            if start >= end or start >= len(msgs):
                return _mutate_return(
                    "⚠️ Invalid range. Refresh and verify indices.")
            if not summary_text or not summary_text.strip():
                return _mutate_return("⚠️ Summary text is empty.")

            if not config:
                return _mutate_return(
                    "⚠️ Config unavailable — cannot create summary message.")

            # Create the summary message
            summary_content = f"{SUMMARY_MARKER}\n{summary_text.strip()}"
            summary_msg = SystemMessage(summary_content, config)
            summary_msg.is_system_generated_message = True

            is_append = "Append" in resum_mode

            if is_append:
                # ── Append mode ──
                # Keep existing summary messages, remove only non-summary
                # messages in the range, then insert new summary after
                # the last existing summary.
                indices_to_remove = []
                for i in range(start, end):
                    if i < len(msgs) and not _is_summary_message(msgs[i]):
                        indices_to_remove.append(i)

                for i in reversed(indices_to_remove):
                    msgs.pop(i)

                # Find insertion point: after last existing summary, or
                # after system prompt if none found.
                insert_pos = 1
                for i in range(len(msgs)):
                    if _is_summary_message(msgs[i]):
                        insert_pos = i + 1

                msgs.insert(insert_pos, summary_msg)

                removed_count = len(indices_to_remove)
                logger.info(
                    f"Summarizer: Appended summary at [{insert_pos}], "
                    f"removed {removed_count} non-summary messages")
                return _mutate_return(
                    f"✅ **Appended** new summary at position `[{insert_pos}]`. "
                    f"Removed {removed_count} non-summary messages from range "
                    f"`[{start}–{end - 1}]`. Existing summaries preserved. "
                    f"Cache is intact for messages before `[{start}]`.",
                    msgs,
                )
            else:
                # ── Replace mode ──
                # Remove everything in [start:end] and insert single summary.
                removed_count = end - start
                del msgs[start:end]
                msgs.insert(start, summary_msg)

                logger.info(
                    f"Summarizer: Replaced [{start}–{end - 1}] "
                    f"({removed_count} msgs) with summary at [{start}]")

                cache_note = ""
                if start > 0:
                    cache_note = (
                        f" Prompt cache preserved for messages `[0]`–`[{start - 1}]` "
                        f"on the next LLM request. The summary itself will be "
                        f"cached after the first subsequent request."
                    )

                return _mutate_return(
                    f"✅ **Replaced** {removed_count} messages "
                    f"`[{start}–{end - 1}]` with summary at `[{start}]`."
                    f"{cache_note}",
                    msgs,
                )

        def on_cancel_summary():
            return (
                "",                              # review_box
                "",                              # review_info
                "",                              # summary_output_box
                gr.update(interactive=False),     # accept_btn
                gr.update(interactive=False),     # regen_btn
                "Cleared.",                       # sum_status
            )

        # ── Wire summarizer events ──
        load_review_btn.click(
            on_load_review,
            inputs=[sum_start, sum_end],
            outputs=[review_box, review_info],
        )

        gen_summary_btn.click(
            on_generate_summary,
            inputs=[sum_start, sum_end, summary_prompt_box, cache_checkbox,
                    review_box, resum_mode, sum_max_tokens],
            outputs=[sum_status, summary_output_box,
                     accept_summary_btn, regen_summary_btn],
        )

        regen_summary_btn.click(
            on_generate_summary,
            inputs=[sum_start, sum_end, summary_prompt_box, cache_checkbox,
                    review_box, resum_mode, sum_max_tokens],
            outputs=[sum_status, summary_output_box,
                     accept_summary_btn, regen_summary_btn],
        )

        accept_summary_btn.click(
            on_accept_summary,
            inputs=[sum_start, sum_end, summary_output_box, resum_mode],
            outputs=mutate_outs,
        )

        cancel_summary_btn.click(
            on_cancel_summary,
            outputs=[review_box, review_info, summary_output_box,
                     accept_summary_btn, regen_summary_btn, sum_status],
        )
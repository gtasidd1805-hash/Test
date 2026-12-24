import re
from enum import Enum
import logging
from threading import Thread, Lock
import time
from typing import Any
from src.config.definitions.llm_definitions import NarrationHandlingEnum
from src.llm.ai_client import AIClient
from src.llm.sentence_content import SentenceTypeEnum, SentenceContent
from src.characters_manager import Characters
from src.conversation.conversation_log import conversation_log
from src.conversation.action import Action
from src.llm.sentence_queue import SentenceQueue
from src.llm.sentence import Sentence
from src.remember.remembering import Remembering
from src.output_manager import ChatManager
from src.review_manager import get_review_manager
from src.llm.messages import (
    AssistantMessage,
    join_message,
    leave_message,
    SystemMessage,
    UserMessage,
)
from src.conversation.context import (
    add_or_update_result,
    context as Context,
)
from src.llm.message_thread import message_thread
from src.conversation.conversation_type import (
    conversation_type,
    multi_npc,
    pc_to_npc,
    radiant,
)
from src.character_manager import Character
from src.http.communication_constants import (
    communication_constants as comm_consts,
)
from src.stt import Transcriber
import src.utils as utils
from src.config.config_loader import ConfigLoader


class conversation_continue_type(Enum):
    NPC_TALK = 1
    PLAYER_TALK = 2
    END_CONVERSATION = 3


class Conversation:
    TOKEN_LIMIT_PERCENT: float = 0.9
    TOKEN_LIMIT_RELOAD_MESSAGES: float = 0.1
    """Controls the flow of a conversation."""

    def __init__(
        self,
        context_for_conversation: Context,
        output_manager: ChatManager,
        rememberer: Remembering,
        llm_client: AIClient,
        stt: Transcriber | None,
        mic_input: bool,
        mic_ptt: bool,
    ) -> None:
        self.__context: Context = context_for_conversation
        self.__mic_input: bool = mic_input
        self.__mic_ptt: bool = mic_ptt
        self.__allow_interruption: bool = (
            context_for_conversation.config.allow_interruption
        )
        self.__stt: Transcriber | None = stt
        self.__events_refresh_time: float = (
            context_for_conversation.config.events_refresh_time
        )
        self.__transcribed_text: str | None = None

        if (
            not self.__context.npcs_in_conversation
            .contains_player_character()
        ):
            self.__conversation_type: conversation_type = radiant(
                context_for_conversation.config
            )
        else:
            self.__conversation_type: conversation_type = pc_to_npc(
                context_for_conversation.config
            )

        self.__messages: message_thread = message_thread(
            self.__context.config, None
        )
        self.__log_prompt_on_next_regen: bool = False
        self.__output_manager: ChatManager = output_manager
        self.__rememberer: Remembering = rememberer
        self.__llm_client = llm_client
        self.__has_already_ended: bool = False
        self.__allow_mic_input: bool = True
        self.__sentences: SentenceQueue = SentenceQueue()
        self.__generation_thread: Thread | None = None
        self.__generation_start_lock: Lock = Lock()

        self.last_sentence_audio_length = 0
        self.last_sentence_start_time = time.time()
        self.__end_conversation_keywords = utils.parse_keywords(
            context_for_conversation.config.end_conversation_keyword
        )

        # Generated response playlist. Items are transferred here from the
        # SentenceQueue before being selected for playback.
        self.__response_items: list[Sentence] = []
        self.__playback_position: int = 0
        self.__last_played_item_index: int = -1
        self.__response_active: bool = False

        # Hotkey requests are written by GameStateManager's monitor thread.
        self.__interrupt_requested: bool = False
        self.__manual_next_requested: bool = False
        self.__manual_previous_requested: bool = False
        self.__control_request_lock: Lock = Lock()

        self.__player_turn_for_undo: bool = False

    @property
    def has_already_ended(self) -> bool:
        return self.__has_already_ended

    @property
    def context(self) -> Context:
        return self.__context

    @property
    def output_manager(self) -> ChatManager:
        return self.__output_manager

    @property
    def transcribed_text(self) -> str | None:
        return self.__transcribed_text

    @property
    def stt(self) -> Transcriber | None:
        return self.__stt

    @property
    def is_undo_allowed(self) -> bool:
        """True when the player can safely undo messages."""
        return self.__player_turn_for_undo

    def _apply_raw_response_formatting(self):
        """Apply raw formatting only to a normally completed response."""
        raw = getattr(self.__sentences, "raw_response", None)
        if not raw or not raw.strip():
            return

        raw = raw.strip()

        if self._response_needs_trimming(raw):
            raw = self._trim_to_last_complete_sentence(raw)

        speaker_name = getattr(
            self.__sentences, "response_speaker_name", ""
        )
        is_multi = getattr(
            self.__sentences, "response_is_multi_npc", False
        )

        formatted = self._format_raw_response(
            raw, speaker_name, is_multi
        )

        if formatted:
            self.__messages.set_last_assistant_raw_text(formatted)
            logging.debug(
                f"Applied raw response formatting: {formatted[:100]}..."
            )

        self.__sentences.raw_response = None

    def _response_needs_trimming(self, raw: str) -> bool:
        """Check whether raw text ends with an incomplete fragment."""
        if not raw:
            return False
        return raw[-1] not in '.!?*"\')]\n'

    def _trim_to_last_complete_sentence(self, raw: str) -> str:
        """Trim raw text using the last processed sentence as reference."""
        last_msg = self.__messages.get_last_assistant_message()
        if not last_msg:
            return raw

        last_text = last_msg.get_last_sentence_text()
        if not last_text:
            return raw

        words = last_text.split()
        for num_words in [
            min(len(words), 6),
            min(len(words), 4),
            min(len(words), 2),
            1,
        ]:
            search_key = " ".join(words[-num_words:])
            pos = raw.rfind(search_key)
            if pos >= 0:
                end_pos = pos + len(search_key)
                while (
                    end_pos < len(raw)
                    and raw[end_pos] in '.!?*"\')]\n\r'
                ):
                    end_pos += 1

                trimmed = raw[:end_pos].rstrip()
                if trimmed:
                    return trimmed

        return raw

    def _format_raw_response(
        self,
        raw_response: str,
        speaker_name: str,
        is_multi_npc: bool,
    ) -> str:
        """Format raw response text while preserving metadata lines."""
        if is_multi_npc:
            return raw_response.strip()

        lines = raw_response.split("\n")
        result_lines = []
        name_inserted = False

        for line in lines:
            stripped = line.strip()

            if (
                not name_inserted
                and stripped
                and not self._is_metadata_line(stripped)
            ):
                if speaker_name and stripped.lower().startswith(
                    speaker_name.lower() + ":"
                ):
                    result_lines.append(stripped)
                elif speaker_name:
                    result_lines.append(
                        f"{speaker_name}: {stripped}"
                    )
                else:
                    result_lines.append(stripped)
                name_inserted = True
            else:
                result_lines.append(stripped if stripped else "")

        if not name_inserted and speaker_name:
            result_lines.append(f"{speaker_name}:")

        return "\n".join(result_lines).strip()

    @staticmethod
    def _is_metadata_line(line: str) -> bool:
        """Single-NPC lines beginning with '[' are metadata/control tags."""
        return line.strip().startswith("[")

    # ============================================================
    # Conversation Controls
    # ============================================================

    def __control_bool(
        self, identifier: str, fallback: bool = False
    ) -> bool:
        """Live-read a control toggle from config definitions."""
        try:
            return bool(
                self.__context.config.definitions.get_bool_value(
                    identifier
                )
            )
        except Exception:
            return fallback

    def request_interrupt(self) -> None:
        """Request an interrupt without cutting the current game voiceline."""
        if not self.__response_active:
            return

        with self.__control_request_lock:
            self.__interrupt_requested = True

    def request_next_line(self) -> None:
        """Request the next line during manual playback."""
        if not self.__response_active:
            return

        with self.__control_request_lock:
            self.__manual_next_requested = True

    def request_previous_line(self) -> None:
        """Request a rewind/replay during manual playback."""
        if not self.__response_active:
            return

        with self.__control_request_lock:
            self.__manual_previous_requested = True

    def __consume_interrupt_request(self) -> bool:
        with self.__control_request_lock:
            requested = self.__interrupt_requested
            self.__interrupt_requested = False
            return requested

    def __clear_manual_requests(self) -> None:
        with self.__control_request_lock:
            self.__manual_next_requested = False
            self.__manual_previous_requested = False

    def __reset_response_playback(
        self, active: bool = True
    ) -> None:
        self.__response_items = []
        self.__playback_position = 0
        self.__last_played_item_index = -1
        self.__response_active = active
        self.__clear_manual_requests()

        with self.__control_request_lock:
            self.__interrupt_requested = False

    def __append_response_item(
        self, sentence: Sentence | None
    ) -> bool:
        if sentence is None:
            return False

        # ChatManager's empty system sentence is only a queue wake-up signal.
        if (
            sentence.is_system_generated_sentence
            and not (sentence.text or "").strip()
        ):
            return False

        self.__response_items.append(sentence)
        return True

    def __drain_response_items(
        self, wait_timeout: float = 0.0
    ) -> int:
        """Transfer generated queue items into the response playlist."""
        added = 0

        if wait_timeout > 0:
            if self.__append_response_item(
                self.__sentences.get_next_sentence_with_timeout(
                    wait_timeout
                )
            ):
                added += 1

        while True:
            sentence = self.__sentences.get_nowait()
            if sentence is None:
                break

            if self.__append_response_item(sentence):
                added += 1

        return added

    def __audible_item_indices(self) -> list[int]:
        """Return playable items; cut narrations stay between these items."""
        result: list[int] = []

        for index, sentence in enumerate(self.__response_items):
            if not (sentence.text or "").strip():
                continue
            if self.__is_cut_narration(sentence):
                continue
            result.append(index)

        return result

    def __format_response_contents(
        self, contents: list[SentenceContent]
    ) -> str:
        """Format committed speech/narration contents for history."""
        if not contents:
            return ""

        is_multi = (
            self.__context.npcs_in_conversation
            .contains_multiple_npcs()
        )
        narration_start, narration_end = (
            self.__context.config.get_narration_indicators()
        )

        result = ""
        last_speaker: Character | None = None
        last_type: SentenceTypeEnum | None = None

        for content in contents:
            speaker = content.speaker
            sentence_type = content.sentence_type
            text = (content.text or "").strip()

            if not text:
                continue

            if is_multi and speaker is not last_speaker:
                if last_type == SentenceTypeEnum.NARRATION:
                    result += narration_end

                result += f"\n{speaker.name}:"
                last_speaker = speaker
                last_type = None

            if (
                sentence_type == SentenceTypeEnum.NARRATION
                and last_type != SentenceTypeEnum.NARRATION
            ):
                result += f" {narration_start}"
            elif (
                sentence_type == SentenceTypeEnum.SPEECH
                and last_type == SentenceTypeEnum.NARRATION
            ):
                result += f"{narration_end} "
            else:
                result += " "

            result += text
            last_type = sentence_type

        if last_type == SentenceTypeEnum.NARRATION:
            result += narration_end

        result = utils.remove_extra_whitespace(result).strip()

        if not is_multi:
            first_speaker = contents[0].speaker
            if first_speaker and not result.lower().startswith(
                first_speaker.name.lower() + ":"
            ):
                result = f"{first_speaker.name}: {result}"

        return result

    def __rebuild_committed_history(self) -> None:
        """Save played speech plus its attached cut narrations.

        Example:
            speech 1, narration 1, speech 2, narration 2

        Committing speech 1 saves speech 1 and narration 1. Speech 2 and
        narration 2 remain excluded until speech 2 is actually played.
        """
        item_index = self.__last_played_item_index

        if (
            item_index < 0
            or item_index >= len(self.__response_items)
        ):
            return

        selected: list[Sentence] = []

        for sentence in self.__response_items[: item_index + 1]:
            if sentence.is_system_generated_sentence:
                continue
            if sentence.speaker.is_player_character:
                continue
            if (sentence.text or "").strip():
                selected.append(sentence)

        # Preserve generated cut narrations attached to the played line,
        # stopping at the first unplayed audible line.
        for sentence in self.__response_items[item_index + 1 :]:
            if self.__is_cut_narration(sentence):
                if (sentence.text or "").strip():
                    selected.append(sentence)
                continue

            if (sentence.text or "").strip():
                break

        if not selected:
            return

        last_message = self.__messages.get_last_message()

        if not isinstance(last_message, AssistantMessage):
            last_message = AssistantMessage(self.__context.config)
            last_message.is_multi_npc_message = (
                self.__context.npcs_in_conversation
                .contains_multiple_npcs()
            )
            self.__messages.add_message(last_message)

        contents = [
            sentence.content for sentence in selected
        ]
        last_message.replace_sentence_contents(contents)

        formatted = self.__format_response_contents(contents)
        last_message.text = formatted
        last_message._raw_text_override = formatted

    def __commit_played_prefix_and_stop(self) -> None:
        """Stop generation and retain only played/committed history."""
        self.__stop_generation()

        # Capture narrations that reached the queue before generation stopped.
        self.__drain_response_items()
        self.__sentences.clear()
        self.__sentences.raw_response = None

        self.__rebuild_committed_history()
        self.__response_active = False
        self.__clear_manual_requests()

        with self.__control_request_lock:
            self.__interrupt_requested = False

    def __wait_for_current_voiceline(self) -> str | None:
        """Wait for the current game line; report interrupt/STT requests."""
        while (
            time.time() - self.last_sentence_start_time
            < self.last_sentence_audio_length
        ):
            if self.__stt and self.__stt.has_player_spoken:
                return "stt"
            if self.__consume_interrupt_request():
                return "interrupt"
            time.sleep(0.01)

        if self.__stt and self.__stt.has_player_spoken:
            return "stt"
        if self.__consume_interrupt_request():
            return "interrupt"

        return None

    def __is_cut_narration(self, sentence: Sentence) -> bool:
        """True for narrations saved to history but not sent to the game."""
        if not sentence:
            return False

        return (
            sentence.is_narration
            and not sentence.voice_file
            and self.__context.config.narration_handling
            == NarrationHandlingEnum.CUT_NARRATIONS
        )

    def __add_sentence_to_messages(
        self, sentence: Sentence
    ) -> None:
        """Add one sentence to history using the normal message behavior."""
        if not sentence:
            return

        if (
            not sentence.is_system_generated_sentence
            and not sentence.speaker.is_player_character
        ):
            last_message = self.__messages.get_last_message()

            if not isinstance(last_message, AssistantMessage):
                last_message = AssistantMessage(
                    self.__context.config
                )
                last_message.is_multi_npc_message = (
                    self.__context.npcs_in_conversation
                    .contains_multiple_npcs()
                )
                self.__messages.add_message(last_message)

            last_message.add_sentence(sentence)

    # ============================================================
    # Settings and character updates
    # ============================================================

    @utils.time_it
    def hot_swap_settings(
        self,
        config: ConfigLoader,
        llm_client: AIClient,
        chat_manager: ChatManager,
        rememberer: Remembering,
        stt: Transcriber | None = None,
    ) -> bool:
        """Attempt to hot-swap settings without ending the conversation."""
        try:
            self.__output_manager = chat_manager
            self.__rememberer = rememberer
            self.__llm_client = llm_client

            self.__allow_interruption = config.allow_interruption
            self.__events_refresh_time = config.events_refresh_time
            self.__end_conversation_keywords = utils.parse_keywords(
                config.end_conversation_keyword
            )

            if stt is not None:
                self.__stt = stt

            if self.__context:
                success = self.__context.hot_swap_settings(
                    config, llm_client, rememberer
                )
                if not success:
                    return False

            if (
                not self.__context.npcs_in_conversation
                .contains_player_character()
            ):
                self.__conversation_type = radiant(config)
            elif (
                self.__context.npcs_in_conversation
                .active_character_count()
                >= 3
            ):
                self.__conversation_type = multi_npc(config)
            else:
                self.__conversation_type = pc_to_npc(config)

            if self.__messages and len(self.__messages) > 0:
                new_prompt = (
                    self.__conversation_type.generate_prompt(
                        self.__context
                    )
                )
                self.__conversation_type.adjust_existing_message_thread(
                    new_prompt, self.__messages
                )

            if self.__messages:
                self.__messages.hot_swap_settings(config)

            logging.info(
                "Conversation hot-swap completed successfully"
            )
            return True
        except Exception as e:
            logging.error(f"Conversation hot-swap failed: {e}")
            return False

    @utils.time_it
    def add_or_update_character(
        self, new_character: list[Character]
    ):
        """Add or update characters in the conversation."""
        update_result = self.__context.add_or_update_characters(
            new_character
        )

        if any(
            not npc.is_player_character
            for npc in update_result.added_npcs
        ):
            self.__log_prompt_on_next_regen = True

        if len(update_result.removed_npcs) > 0:
            all_characters = (
                self.__context.npcs_in_conversation
                .get_all_characters()
            )
            all_characters.extend(update_result.removed_npcs)
            self.__save_conversation_log_for_characters(
                all_characters
            )

        for update_message in self.generate_add_or_remove_messages(
            update_result
        ):
            self.__messages.add_message(update_message)

    @utils.time_it
    def generate_add_or_remove_messages(
        self, update_result: add_or_update_result
    ) -> list[str]:
        add_or_remove_messages = []

        for npc in update_result.added_npcs:
            if not npc.is_player_character:
                add_or_remove_messages.append(
                    join_message(npc, self.__context.config)
                )

        for npc in update_result.removed_npcs:
            if not npc.is_player_character:
                add_or_remove_messages.append(
                    leave_message(npc, self.__context.config)
                )

        return add_or_remove_messages

    @utils.time_it
    def start_conversation(self) -> tuple[str, Sentence | None]:
        """Start a new conversation."""
        greeting: UserMessage | None = (
            self.__conversation_type.get_user_message(
                self.__context, self.__messages
            )
        )

        if greeting:
            self.__messages.add_message(greeting)
            self.__start_generating_npc_sentences()
            return comm_consts.KEY_REPLYTYPE_NPCTALK, None

        self.__player_turn_for_undo = True
        return comm_consts.KEY_REPLYTYPE_PLAYERTALK, None

    @utils.time_it
    def continue_conversation(self) -> tuple[str, Sentence | None]:
        """Advance automatic or manual response playback."""
        if self.has_already_ended:
            return comm_consts.KEY_REPLYTYPE_ENDCONVERSATION, None

        if self.__llm_client.is_too_long(
            self.__messages, self.TOKEN_LIMIT_PERCENT
        ):
            self.__initiate_reload_conversation()

        if self.__stt and self.__stt.has_player_spoken:
            self.__commit_played_prefix_and_stop()
            return comm_consts.KEY_REQUESTTYPE_TTS, None

        if self.__consume_interrupt_request():
            self.__commit_played_prefix_and_stop()
            self.__player_turn_for_undo = True
            return comm_consts.KEY_REPLYTYPE_PLAYERTALK, None

        if (
            self.__mic_input
            and self.__allow_interruption
            and not self.__mic_ptt
            and not self.__stt.is_listening
            and self.__allow_mic_input
            and not isinstance(self.__conversation_type, radiant)
        ):
            self.__stt.start_listening(self.__get_mic_prompt())

        while True:
            self.__drain_response_items()

            if get_review_manager().is_pending:
                return comm_consts.KEY_REPLYTYPE_NPCTALK, None

            if self.__consume_interrupt_request():
                self.__commit_played_prefix_and_stop()
                self.__player_turn_for_undo = True
                return comm_consts.KEY_REPLYTYPE_PLAYERTALK, None

            generation_complete = (
                not self.__sentences.is_more_to_come
            )
            audible_indices = self.__audible_item_indices()
            manual_mode = self.__control_bool(
                "manual_playback_enabled", False
            )

            target_position: int | None = None
            rewind = False

            if manual_mode:
                with self.__control_request_lock:
                    previous_requested = (
                        self.__manual_previous_requested
                    )
                    next_requested = self.__manual_next_requested

                if previous_requested:
                    if self.__playback_position <= 0:
                        with self.__control_request_lock:
                            self.__manual_previous_requested = False
                        return (
                            comm_consts.KEY_REPLYTYPE_NPCTALK,
                            None,
                        )

                    # If two lines were committed, replay line one. If only
                    # one was committed, replay that first line again.
                    target_position = max(
                        0, self.__playback_position - 2
                    )
                    rewind = True
                elif next_requested:
                    target_position = self.__playback_position
                else:
                    if (
                        generation_complete
                        and self.__playback_position
                        >= len(audible_indices)
                    ):
                        break

                    return comm_consts.KEY_REPLYTYPE_NPCTALK, None
            else:
                # Prevent stale manual requests from firing after switching
                # back to automatic playback.
                self.__clear_manual_requests()
                target_position = self.__playback_position

            if target_position >= len(audible_indices):
                if generation_complete:
                    if manual_mode:
                        with self.__control_request_lock:
                            self.__manual_next_requested = False
                            self.__manual_previous_requested = False
                    break

                # Short waits keep hotkeys and Response Review responsive.
                self.__drain_response_items(wait_timeout=0.25)
                continue

            item_index = audible_indices[target_position]
            next_sentence = self.__response_items[item_index]

            if manual_mode:
                with self.__control_request_lock:
                    if rewind:
                        self.__manual_previous_requested = False
                    else:
                        self.__manual_next_requested = False

            wait_result = self.__wait_for_current_voiceline()

            if wait_result == "interrupt":
                self.__commit_played_prefix_and_stop()
                self.__player_turn_for_undo = True
                return comm_consts.KEY_REPLYTYPE_PLAYERTALK, None

            if wait_result == "stt":
                self.__commit_played_prefix_and_stop()
                return comm_consts.KEY_REQUESTTYPE_TTS, None

            if (
                comm_consts.ACTION_REMOVECHARACTER
                in next_sentence.actions
            ):
                self.__context.remove_character(
                    next_sentence.speaker
                )

            old_position = self.__playback_position
            self.__playback_position = target_position + 1
            self.__last_played_item_index = item_index

            # Rebuilding also removes later narrations after a rewind.
            self.__rebuild_committed_history()

            if self.__playback_position < old_position:
                logging.debug(
                    "Manual playback rewound response history to "
                    f"position {self.__playback_position}"
                )

            self.last_sentence_audio_length = (
                next_sentence.voice_line_duration
                + self.__context.config.wait_time_buffer
            )
            self.last_sentence_start_time = time.time()

            return comm_consts.KEY_REPLYTYPE_NPCTALK, next_sentence

        # Response playback is complete. Attach trailing cut narrations and
        # only now permit complete raw-response formatting.
        self.__drain_response_items()
        self.__rebuild_committed_history()
        self.__response_active = False
        self.__clear_manual_requests()
        self._apply_raw_response_formatting()
        self.last_sentence_audio_length = 0

        if self.__conversation_type.should_end(
            self.__context, self.__messages
        ):
            self.initiate_end_sequence()
            return comm_consts.KEY_REPLYTYPE_NPCTALK, None

        new_user_message = (
            self.__conversation_type.get_user_message(
                self.__context, self.__messages
            )
        )

        if new_user_message:
            self.__messages.add_message(new_user_message)
            self.__start_generating_npc_sentences()
            return comm_consts.KEY_REPLYTYPE_NPCTALK, None

        self.__player_turn_for_undo = True
        return comm_consts.KEY_REPLYTYPE_PLAYERTALK, None

    @utils.time_it
    def process_player_input(
        self, player_text: str
    ) -> tuple[str, bool, Sentence | None]:
        """Submit player text or microphone input to the conversation."""
        player_character = (
            self.__context.npcs_in_conversation
            .get_player_character()
        )

        if not player_character:
            return "", False, None

        events_need_updating: bool = False

        with self.__generation_start_lock:
            self.__player_turn_for_undo = False

            if self.__response_active:
                # Stop generation, discard unplayed speech, and preserve the
                # played prefix before appending the new UserMessage.
                self.__commit_played_prefix_and_stop()
            else:
                self.__stop_generation()
                self.__sentences.clear()

            if self.__mic_input and len(player_text) == 0:
                player_text = None

                if (
                    not self.__stt.is_listening
                    and self.__allow_mic_input
                ):
                    self.__stt.start_listening(
                        self.__get_mic_prompt()
                    )

                input_wait_start_time = time.time()

                while not player_text:
                    player_text = (
                        self.__stt.get_latest_transcription()
                    )

                if (
                    time.time() - input_wait_start_time
                    >= self.__events_refresh_time
                ):
                    events_need_updating = True
                    logging.debug("Updating game events...")
                    return (
                        player_text,
                        events_need_updating,
                        None,
                    )

                self.__stt.stop_listening()

            new_message: UserMessage = UserMessage(
                self.__context.config,
                player_text,
                player_character.name,
                False,
            )
            new_message.is_multi_npc_message = (
                self.__context.npcs_in_conversation
                .contains_multiple_npcs()
            )
            new_message = self.update_game_events(new_message)
            self.__messages.add_message(new_message)

            player_voiceline = self.__get_player_voiceline(
                player_character, player_text
            )
            text = new_message.text
            logging.log(23, f"Text passed to NPC: {text}")

        ejected_npc = self.__does_dismiss_npc_from_conversation(
            text
        )

        if ejected_npc:
            self.__prepare_eject_npc_from_conversation(
                ejected_npc
            )
        elif self.__has_conversation_ended(text):
            new_message.is_system_generated_message = True
            self.initiate_end_sequence()
        else:
            self.__start_generating_npc_sentences()

        return (
            player_text,
            events_need_updating,
            player_voiceline,
        )

    def __get_mic_prompt(self):
        return (
            "This is a conversation with "
            f"{self.__context.get_character_names_as_text(False)} "
            f"in {self.__context.location}."
        )

    @utils.time_it
    def __get_player_voiceline(
        self,
        player_character: Character | None,
        player_text: str,
    ) -> Sentence | None:
        """Synthesize player input when player voicing is enabled."""
        player_character_voiced_sentence: Sentence | None = None

        if self.__should_voice_player_input(player_character):
            player_character_voiced_sentence = (
                self.__output_manager.generate_sentence(
                    SentenceContent(
                        player_character,
                        player_text,
                        SentenceTypeEnum.SPEECH,
                        False,
                    )
                )
            )

            if player_character_voiced_sentence.error_message:
                player_message_content = SentenceContent(
                    player_character,
                    player_text,
                    SentenceTypeEnum.SPEECH,
                    False,
                )
                player_character_voiced_sentence = Sentence(
                    player_message_content, "", 2.0
                )

        return player_character_voiced_sentence

    @utils.time_it
    def update_context(
        self,
        location: str | None,
        time: int,
        custom_ingame_events: list[str],
        weather: str,
        custom_context_values: dict[str, Any],
    ):
        """Update location, time, events, weather, and custom values."""
        old_location = self.__context.location
        old_time = self.__context.ingame_time
        old_weather = self.__context.weather

        self.__context.update_context(
            location,
            time,
            custom_ingame_events,
            weather,
            custom_context_values,
        )

        try:
            prompt_context_changed = (
                old_location != self.__context.location
                or old_time != self.__context.ingame_time
                or old_weather != self.__context.weather
            )

            if (
                prompt_context_changed
                and self.__messages
                and len(self.__messages) > 0
            ):
                new_prompt = (
                    self.__conversation_type.generate_prompt(
                        self.__context
                    )
                )
                is_multi = (
                    self.__context.npcs_in_conversation
                    .contains_multiple_npcs()
                )
                self.__messages.modify_messages(
                    new_prompt,
                    multi_npc_conversation=is_multi,
                    remove_system_flagged_messages=False,
                )
        except Exception as e:
            logging.debug(
                "Failed to refresh system prompt after context "
                f"update: {e}"
            )

        if self.__context.have_actors_changed:
            self.__update_conversation_type()
            self.__context.have_actors_changed = False

    @utils.time_it
    def __update_conversation_type(self):
        """Switch between radiant, PC-to-NPC, and multi-NPC modes."""
        if not self.__has_already_ended:
            self.__stop_generation()
            self.__sentences.clear()
            self.__reset_response_playback(active=False)

            if (
                not self.__context.npcs_in_conversation
                .contains_player_character()
            ):
                self.__conversation_type = radiant(
                    self.__context.config
                )
            elif (
                self.__context.npcs_in_conversation
                .active_character_count()
                >= 3
            ):
                self.__conversation_type = multi_npc(
                    self.__context.config
                )
            else:
                self.__conversation_type = pc_to_npc(
                    self.__context.config
                )

            is_initial_prompt = (
                not self.__messages.has_message_type(SystemMessage)
            )
            should_log_prompt = (
                is_initial_prompt
                or self.__log_prompt_on_next_regen
            )
            new_prompt = (
                self.__conversation_type.generate_prompt(
                    self.__context,
                    should_log=should_log_prompt,
                )
            )
            self.__log_prompt_on_next_regen = False

            if is_initial_prompt:
                self.__messages = message_thread(
                    self.__context.config, new_prompt
                )
            else:
                self.__conversation_type.adjust_existing_message_thread(
                    new_prompt, self.__messages
                )
                self.reload_and_cull_thread(new_prompt)

    @utils.time_it
    def reload_and_cull_thread(self, new_prompt):
        """Reload the thread and summarize removed old messages."""
        removed_messages = self.__messages.reload_message_thread(
            new_prompt,
            self.__llm_client.is_too_long,
            self.TOKEN_LIMIT_RELOAD_MESSAGES,
        )

        if len(removed_messages) > 0:
            removed_messages_thread = message_thread(
                self.__context.config, None
            )

            for message in removed_messages:
                removed_messages_thread.add_message(message)

            self.__save_summary_for_characters(
                removed_messages_thread,
                self.__context.npcs_in_conversation
                .get_all_characters(),
                True,
            )
            conversation_log.save_conversation_log(
                self.__context.npcs_in_conversation
                .get_all_characters(),
                removed_messages,
                self.__context.world_id,
            )

    @utils.time_it
    def update_game_events(
        self, message: UserMessage
    ) -> UserMessage:
        """Add recent in-game events to the player's message."""
        all_ingame_events = (
            self.__context.get_context_ingame_events()
        )
        max_events = min(
            len(all_ingame_events),
            self.__context.config.max_count_events,
        )

        message.add_event(all_ingame_events[-max_events:])
        self.__context.clear_context_ingame_events()

        if message.count_ingame_events() > 0:
            logging.log(
                28,
                "In-game events since previous exchange:\n"
                f"{message.get_ingame_events_text()}",
            )

        return message

    @utils.time_it
    def retrieve_sentence_from_queue(self) -> Sentence | None:
        """Retrieve and add the next sentence using legacy queue behavior."""
        next_sentence = self.__sentences.get_next_sentence()

        if not next_sentence:
            return None

        self.__add_sentence_to_messages(next_sentence)
        return next_sentence

    @utils.time_it
    def initiate_end_sequence(self):
        """Replace remaining playback with a goodbye/end action."""
        if not self.__has_already_ended:
            config = self.__context.config
            self.__stop_generation()
            self.__sentences.clear()

            if self.__stt:
                self.__stt.stop_listening()
                self.__allow_mic_input = False

            npc = (
                self.__context.npcs_in_conversation
                .last_added_character
            )

            if npc:
                goodbye_sentence = (
                    self.__output_manager.generate_sentence(
                        SentenceContent(
                            npc,
                            config.goodbye_npc_response,
                            SentenceTypeEnum.SPEECH,
                            True,
                        )
                    )
                )

                if goodbye_sentence:
                    goodbye_sentence.actions.append(
                        comm_consts.ACTION_ENDCONVERSATION
                    )
                    self.__sentences.put(goodbye_sentence)
                    self.__reset_response_playback(active=True)

    @utils.time_it
    def contains_character(self, ref_id: str) -> bool:
        for actor in (
            self.__context.npcs_in_conversation
            .get_all_characters()
        ):
            if actor.ref_id == ref_id:
                return True
        return False

    @utils.time_it
    def get_character(
        self, ref_id: str
    ) -> Character | None:
        for actor in (
            self.__context.npcs_in_conversation
            .get_all_characters()
        ):
            if actor.ref_id == ref_id:
                return actor
        return None

    @utils.time_it
    def delete_last_response(self) -> tuple[bool, str]:
        """Delete the last complete player or NPC response."""
        return self.__messages.delete_last_response()

    @utils.time_it
    def end(self):
        """End the conversation and save its summary/log."""
        self.__has_already_ended = True
        self.__stop_generation()
        self.__sentences.clear()
        self.__reset_response_playback(active=False)
        self.__save_summary()

    @utils.time_it
    def __start_generating_npc_sentences(self):
        """Start a background thread generating one NPC response."""
        with self.__generation_start_lock:
            if not self.__generation_thread:
                self.__player_turn_for_undo = False
                self.__reset_response_playback(active=True)
                self.__sentences.raw_response = None
                self.__sentences.is_more_to_come = True

                self.__generation_thread = Thread(
                    None,
                    self.__output_manager.generate_response,
                    None,
                    [
                        self.__messages,
                        self.__context.npcs_in_conversation,
                        self.__sentences,
                        self.context.config.actions,
                    ],
                )
                self.__generation_thread.start()

    @utils.time_it
    def __stop_generation(self):
        """Stop generation and wait for its thread to finish."""
        self.__output_manager.stop_generation()

        while (
            self.__generation_thread
            and self.__generation_thread.is_alive()
        ):
            time.sleep(0.1)

        self.__generation_thread = None

    @utils.time_it
    def __prepare_eject_npc_from_conversation(
        self, npc: Character
    ):
        if not self.__has_already_ended:
            self.__stop_generation()
            self.__sentences.clear()

            goodbye_sentence = (
                self.__output_manager.generate_sentence(
                    SentenceContent(
                        npc,
                        self.__context.config.goodbye_npc_response,
                        SentenceTypeEnum.SPEECH,
                        False,
                    )
                )
            )

            if goodbye_sentence:
                goodbye_sentence.actions.append(
                    comm_consts.ACTION_REMOVECHARACTER
                )
                self.__sentences.put(goodbye_sentence)
                self.__reset_response_playback(active=True)

    @utils.time_it
    def __save_summary(self):
        """Save conversation log and state for each NPC."""
        self.__save_summary_for_characters(
            self.__messages,
            self.__context.npcs_in_conversation
            .get_all_characters(),
        )

    @utils.time_it
    def save_summary_only(
        self, is_reload: bool = False
    ) -> None:
        """Save a summary/log snapshot without ending the conversation."""
        try:
            messages_snapshot = message_thread(
                self.__context.config, None
            )
            messages_snapshot.add_non_system_messages(
                self.__messages.get_persistent_messages()
            )
            self.__save_summary_for_characters(
                messages_snapshot,
                self.__context.npcs_in_conversation
                .get_all_characters(),
                is_reload=is_reload,
            )
        except Exception as e:
            logging.error(
                f"save_summary_only failed: {e}",
                exc_info=True,
            )

    @utils.time_it
    def __save_conversation_log_for_characters(
        self, characters_to_save_for: list[Character]
    ):
        """Save the conversation JSON log for each NPC."""
        for npc in characters_to_save_for:
            if not npc.is_player_character:
                conversation_log.save_conversation_log(
                    npc,
                    self.__messages.transform_to_openai_messages(
                        self.__messages.get_talk_only()
                    ),
                    self.__context.world_id,
                )

    @utils.time_it
    def __save_summary_for_characters(
        self,
        messages_to_summarize: message_thread,
        characters_to_save_for: list[Character],
        is_reload=False,
    ):
        characters_object = Characters()

        for npc in characters_to_save_for:
            if not npc.is_player_character:
                characters_object.add_or_update_character(npc)

        if self.__context.config.conversation_summary_enabled:
            self.__rememberer.save_conversation_state(
                messages_to_summarize,
                characters_object,
                self.__context.world_id,
                is_reload,
            )
            self.__save_conversation_log_for_characters(
                characters_to_save_for
            )

    @utils.time_it
    def __initiate_reload_conversation(self):
        """Put a gather-thoughts/reload sentence at the queue front."""
        latest_npc = (
            self.__context.npcs_in_conversation
            .last_added_character
        )

        if not latest_npc:
            self.initiate_end_sequence()
            return

        collecting_thoughts_text = (
            self.__context.config.collecting_thoughts_npc_response
        )
        collecting_thoughts_sentence = (
            self.__output_manager.generate_sentence(
                SentenceContent(
                    latest_npc,
                    collecting_thoughts_text,
                    SentenceTypeEnum.SPEECH,
                    True,
                )
            )
        )

        if collecting_thoughts_sentence:
            collecting_thoughts_sentence.actions.append(
                comm_consts.ACTION_RELOADCONVERSATION
            )
            self.__sentences.put_at_front(
                collecting_thoughts_sentence
            )
            self.__reset_response_playback(active=True)

    @utils.time_it
    def reload_conversation(self):
        """Reload the conversation prompt and cull old messages."""
        new_prompt = self.__conversation_type.generate_prompt(
            self.__context
        )
        self.__messages.reload_message_thread(
            new_prompt,
            self.__llm_client.is_too_long,
            self.TOKEN_LIMIT_RELOAD_MESSAGES,
        )

    @utils.time_it
    def __has_conversation_ended(
        self, last_user_text: str
    ) -> bool:
        """Check whether player text contains an end-conversation keyword."""
        transcript_cleaned = utils.clean_text(last_user_text)
        return Transcriber.activation_name_exists(
            transcript_cleaned,
            self.__end_conversation_keywords,
        )

    @utils.time_it
    def __does_dismiss_npc_from_conversation(
        self, last_user_text: str
    ) -> Character | None:
        """Check whether player text dismisses a particular NPC."""
        transcript_cleaned = utils.clean_text(last_user_text)
        words = transcript_cleaned.split()

        for index, word in enumerate(words):
            if word in self.__end_conversation_keywords:
                if index < len(words) - 1:
                    next_word = words[index + 1]

                    for npc_name in (
                        self.__context.npcs_in_conversation
                        .get_all_names()
                    ):
                        if next_word in npc_name.lower().split():
                            return (
                                self.__context.npcs_in_conversation
                                .get_character_by_name(npc_name)
                            )

        return None

    @utils.time_it
    def __should_voice_player_input(
        self, player_character: Character
    ) -> bool:
        game_value: Any = (
            player_character.get_custom_character_value(
                comm_consts.KEY_ACTOR_PC_VOICEPLAYERINPUT
            )
        )

        if game_value is None:
            return self.__context.config.voice_player_input

        return game_value
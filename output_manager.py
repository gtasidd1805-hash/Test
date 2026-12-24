import asyncio
from threading import Lock
import logging
import os
import time
import unicodedata
import wave
import hashlib
import json
from openai import APIConnectionError
from src.llm.output.sentence_accumulator import sentence_accumulator
from src.config.definitions.llm_definitions import NarrationHandlingEnum
from src.llm.output.max_count_sentences_parser import max_count_sentences_parser
from src.llm.output.sentence_length_parser import sentence_length_parser
from src.llm.output.sentence_end_parser import sentence_end_parser
from src.llm.output.actions_parser import actions_parser
from src.llm.output.change_character_parser import change_character_parser
from src.llm.output.narration_parser import narration_parser
from src.llm.output.output_parser import output_parser, sentence_generation_settings
from src.llm.output.tail_sentence_dropper import TailSentenceDropper
from src.llm.sentence_content import SentenceTypeEnum, SentenceContent
from src.conversation.action import Action
from src.llm.sentence_queue import SentenceQueue
from src.config.config_loader import ConfigLoader
from src.llm.sentence import Sentence
from src import utils
from src.characters_manager import Characters
from src.character_manager import Character
from src.llm.message_thread import message_thread
from src.llm.ai_client import AIClient
from src.tts.ttsable import TTSable
from src.tts.synthesization_options import SynthesizationOptions
from src.random_llm_selector import RandomLLMSelector
from src.llm.client_base import ClientBase
from src.llm.key_file_resolver import key_file_resolver
from src.llm.sonnet_cache_connector import SonnetCacheConnector
from src.config.definitions.tts_definitions import TTSEnum
from src.games.gameable import Gameable
from src.tts.piper import Piper
from src.tts.xtts import XTTS
from src.tts.xvasynth import xVASynth
from src.tts.higgs import (
    Higgs,
    strip_higgs_tags,
    HIGGS_TAG_RE,
    HiggsDeliveryState,
)
from src.review_manager import get_review_manager, ReviewDecision


class ChatManager:
    def __init__(
        self,
        config: ConfigLoader,
        tts: TTSable,
        client: AIClient,
        multi_npc_client: AIClient | None = None,
        api_file: str = "secret_keys.json",
        game: Gameable | None = None,
    ):
        self.loglevel = 28
        self.__config: ConfigLoader = config
        self.__tts: TTSable = tts
        self.__client: AIClient = client
        self.__multi_npc_client: AIClient | None = multi_npc_client
        self.__api_file: str = api_file
        self.__is_generating: bool = False
        self.__stop_generation = asyncio.Event()
        self.__tts_access_lock = Lock()
        self.__is_first_sentence: bool = False
        self.__end_of_sentence_chars = [
            ".",
            "?",
            "!",
            ";",
            "。",
            "？",
            "！",
            "；",
            "：",
        ]
        self.__end_of_sentence_chars = [
            unicodedata.normalize("NFKC", char)
            for char in self.__end_of_sentence_chars
        ]
        self.__per_character_clients: dict[str, AIClient] = {}
        self.__logged_tts_characters: set[str] = set()
        self.__per_service_tts: dict[TTSEnum, TTSable] = {}
        self.__game: Gameable | None = game
        self.__higgs_delivery = HiggsDeliveryState()
        self.__higgs_delivery_speaker: Character | None = None

        # Keep vision independent from random/hot-swapped conversation clients.
        self.__vision_client = getattr(client, "_image_client", None)

    def update_multi_npc_client(
        self, multi_npc_client: AIClient | None
    ):
        """Update the multi-NPC client for hot swapping."""
        self.__multi_npc_client = multi_npc_client
        if (
            multi_npc_client
            and getattr(multi_npc_client, "_image_client", None)
            and not self.__vision_client
        ):
            self.__vision_client = multi_npc_client._image_client

    def update_primary_client(self, primary_client: AIClient):
        """Update the primary client used for conversations."""
        self.__client = primary_client
        if getattr(primary_client, "_image_client", None):
            self.__vision_client = primary_client._image_client

    def clear_per_character_client_cache(self):
        """Force per-character clients to be recreated with new settings."""
        self.__per_character_clients.clear()
        logging.info("Cleared per-character LLM client cache")

    def _get_or_create_random_client(self, selection) -> AIClient:
        """Get or create a cached client for a random LLM selection."""
        params_json = json.dumps(
            selection.parameters or {},
            sort_keys=True,
            separators=(",", ":"),
        )
        params_hash = hashlib.md5(
            params_json.encode()
        ).hexdigest()[:8]
        cache_key = (
            f"random_{selection.service}_{selection.model}_{params_hash}"
        )

        if cache_key in self.__per_character_clients:
            logging.info(
                "Reusing cached random LLM client: "
                f"{selection.service}/{selection.model}"
            )
            return self.__per_character_clients[cache_key]

        try:
            selected_secret_key_files = (
                key_file_resolver.get_key_files_for_service(
                    selection.service, self.__api_file
                )
            )
            client = ClientBase(
                selection.service,
                selection.model,
                selection.parameters,
                selection.token_count,
                selected_secret_key_files,
            )
            try:
                client._sonnet_cache_connector = SonnetCacheConnector(
                    getattr(
                        self.__config,
                        "sonnet_prompt_caching_enabled",
                        False,
                    )
                )
            except Exception as e:
                logging.debug(
                    "Failed to attach Sonnet cache connector to random "
                    f"client: {e}"
                )

            self.__per_character_clients[cache_key] = client
            logging.info(
                "Created and cached random LLM client: "
                f"{selection.service}/{selection.model}"
            )
            return client
        except Exception as e:
            logging.error(
                "Failed to create random LLM client for "
                f"{selection.service}/{selection.model}: {e}"
            )
            raise

    def _get_per_character_client(
        self, character: Character
    ) -> AIClient:
        """Get or create the LLM client selected for a character."""
        if not self.__config.allow_per_character_llm_overrides:
            return self.__client

        cache_key = (
            f"{character.ref_id}_{character.llm_service}_"
            f"{character.llm_model}"
        )

        if cache_key in self.__per_character_clients:
            return self.__per_character_clients[cache_key]

        if not character.llm_service or not character.llm_model:
            return self.__client

        try:
            from src.llm.service_provider import llm_service_factory

            service_provider = llm_service_factory.get_provider(
                character.llm_service
            )
            if not service_provider:
                logging.warning(
                    f"Unknown LLM service '{character.llm_service}' for "
                    f"character {character.name}. Using default client."
                )
                return self.__client

            per_char_client = service_provider.create_client(
                character.llm_model, self.__config
            )
            self.__per_character_clients[cache_key] = per_char_client
            logging.info(
                f"Created per-character LLM client for {character.name} "
                f"using {service_provider.get_display_name()} with model: "
                f"{character.llm_model}"
            )
            return per_char_client
        except Exception as e:
            logging.error(
                "Failed to create per-character LLM client for "
                f"{character.name}: {e}. Using default client."
            )
            return self.__client

    @property
    def tts(self) -> TTSable:
        return self.__tts

    @utils.time_it
    def hot_swap_settings(
        self,
        config: ConfigLoader,
        tts: TTSable,
        client: AIClient,
    ) -> bool:
        """Attempt to hot-swap settings without ending the conversation."""
        try:
            self.__config = config
            self.__tts = tts
            self.__client = client
            self.__per_service_tts.clear()
            self.__vision_client = getattr(client, "_image_client", None)
            self.__per_character_clients.clear()
            self.__logged_tts_characters.clear()
            self.__is_first_sentence = False
            self.__higgs_delivery.reset()
            self.__higgs_delivery_speaker = None

            logging.info("ChatManager hot-swap completed successfully")
            return True
        except Exception as e:
            logging.error(f"ChatManager hot-swap failed: {e}")
            return False

    def _parse_tts_service_str(
        self, value: str | None
    ) -> TTSEnum | None:
        if not value:
            return None

        value_str = str(value).strip().lower()
        if value_str in ("nan", "none", "null", ""):
            return None

        normalized = (
            value_str.replace("-", "")
            .replace("_", "")
            .replace(" ", "")
        )
        mapping = {
            "piper": TTSEnum.PIPER,
            "xtts": TTSEnum.XTTS,
            "xvasynth": TTSEnum.XVASYNTH,
            "xva": TTSEnum.XVASYNTH,
            "higgs": TTSEnum.HIGGS,
        }
        return mapping.get(normalized)

    def _get_or_create_tts(self, service: TTSEnum) -> TTSable:
        try:
            if service == self.__config.tts_service:
                return self.__tts
        except Exception:
            pass

        if service in self.__per_service_tts:
            return self.__per_service_tts[service]

        try:
            if service == TTSEnum.PIPER:
                if not self.__game:
                    raise RuntimeError("Piper requires a game context")
                instance = Piper(self.__config, self.__game)
            elif service == TTSEnum.XTTS:
                if not self.__game:
                    raise RuntimeError("XTTS requires a game context")
                instance = XTTS(self.__config, self.__game)
            elif service == TTSEnum.HIGGS:
                if not self.__game:
                    raise RuntimeError("Higgs requires a game context")
                instance = Higgs(self.__config, self.__game)
            elif service == TTSEnum.XVASYNTH:
                instance = xVASynth(self.__config)
            else:
                instance = self.__tts

            self.__per_service_tts[service] = instance
            return instance
        except Exception as e:
            logging.warning(
                f"Failed to initialize TTS service '{service}': {e}. "
                "Falling back to default TTS."
            )
            return self.__tts

    @utils.time_it
    def generate_sentence(self, content: SentenceContent) -> Sentence:
        """Generate audio for parsed content and return its Sentence."""
        character_to_talk = content.speaker

        # Lip generation, filenames, and fallback TTS always receive clean text.
        # Higgs receives tagged text through tts_text_override when appropriate.
        tts_override = None
        tag_mode = getattr(self.__config, "higgs_tag_mode", "off")

        if tag_mode == "off":
            if HIGGS_TAG_RE.search(content.text or ""):
                clean_text = strip_higgs_tags(content.text).strip()
                content = SentenceContent(
                    content.speaker,
                    clean_text,
                    content.sentence_type,
                    content.is_system_generated_sentence,
                    content.actions,
                )
                text = " " + clean_text + " "
            else:
                text = " " + content.text + " "
        else:
            delivery = self.__higgs_delivery
            if self.__higgs_delivery_speaker is not character_to_talk:
                delivery.reset()
                self.__higgs_delivery_speaker = character_to_talk

            if (
                HIGGS_TAG_RE.search(content.text or "")
                or delivery.partial
                or delivery.active
            ):
                tagged, clean_text = delivery.process(content.text)
                tts_override = tagged
                text = " " + clean_text + " "

                if tag_mode == "clean history":
                    content = SentenceContent(
                        content.speaker,
                        clean_text,
                        content.sentence_type,
                        content.is_system_generated_sentence,
                        content.actions,
                    )
            else:
                text = " " + content.text + " "

        if len(content.text.strip()) < 3:
            logging.debug(
                "Skipping TTS for very short text: "
                f"'{content.text.strip()}'"
            )
            return Sentence(
                SentenceContent(
                    character_to_talk,
                    text,
                    content.sentence_type,
                    True,
                ),
                "",
                0,
            )

        with self.__tts_access_lock:
            try:
                if (
                    self.__config.narration_handling
                    == NarrationHandlingEnum.USE_NARRATOR
                    and content.sentence_type
                    == SentenceTypeEnum.NARRATION
                ):
                    synth_options = SynthesizationOptions(
                        False, self.__is_first_sentence
                    )
                    synth_options.tts_text_override = tts_override
                    logging.info(
                        "TTS for narration: using='default' (narrator)"
                    )
                    audio_file = self.__tts.synthesize(
                        self.__config.narrator_voice,
                        text,
                        self.__config.narrator_voice,
                        self.__config.narrator_voice,
                        "en",
                        synth_options,
                        self.__config.narrator_voice,
                    )
                else:
                    synth_options = SynthesizationOptions(
                        character_to_talk.is_in_combat,
                        self.__is_first_sentence,
                    )
                    synth_options.tts_text_override = tts_override
                    audio_file = ""

                    requested_tts_service_str = (
                        getattr(character_to_talk, "tts_service", None)
                        or ""
                    )
                    selected_tts_service = self._parse_tts_service_str(
                        requested_tts_service_str
                    )

                    if (
                        requested_tts_service_str
                        and selected_tts_service is None
                    ):
                        logging.error(
                            f"Invalid TTS service "
                            f"'{requested_tts_service_str}' specified for "
                            f"character {character_to_talk.name}. Valid "
                            "options: piper, xtts, xvasynth. Using default "
                            "TTS instead."
                        )

                    if (
                        character_to_talk.name
                        not in self.__logged_tts_characters
                    ):
                        final_voice_model = (
                            character_to_talk.advanced_voice_model
                            or character_to_talk.tts_voice_model
                            or character_to_talk.in_game_voice_model
                            or character_to_talk.csv_in_game_voice_model
                            or "unknown"
                        )

                        if selected_tts_service is not None:
                            tts_service_name = (
                                selected_tts_service.display_name
                            )
                        else:
                            tts_service_name = "default"

                        logging.info(
                            f"TTS for {character_to_talk.name}: using "
                            f"{tts_service_name} with voice "
                            f"'{final_voice_model}'"
                        )
                        self.__logged_tts_characters.add(
                            character_to_talk.name
                        )

                    if selected_tts_service is not None:
                        try:
                            tts_instance = self._get_or_create_tts(
                                selected_tts_service
                            )
                            audio_file = tts_instance.synthesize(
                                character_to_talk.tts_voice_model,
                                text,
                                character_to_talk.in_game_voice_model,
                                character_to_talk.csv_in_game_voice_model,
                                character_to_talk.voice_accent,
                                synth_options,
                                character_to_talk.advanced_voice_model,
                            )
                            if not (
                                audio_file
                                and os.path.exists(audio_file)
                                and os.path.getsize(audio_file) > 0
                            ):
                                raise FileNotFoundError(
                                    "Audio file not created or empty: "
                                    f"{audio_file}"
                                )
                        except Exception as e:
                            logging.warning(
                                f"Per-character TTS "
                                f"'{requested_tts_service_str}' failed: {e}. "
                                "Falling back to default TTS."
                            )
                            audio_file = self.__tts.synthesize(
                                character_to_talk.tts_voice_model,
                                text,
                                character_to_talk.in_game_voice_model,
                                character_to_talk.csv_in_game_voice_model,
                                character_to_talk.voice_accent,
                                synth_options,
                                character_to_talk.advanced_voice_model,
                            )
                    else:
                        audio_file = self.__tts.synthesize(
                            character_to_talk.tts_voice_model,
                            text,
                            character_to_talk.in_game_voice_model,
                            character_to_talk.csv_in_game_voice_model,
                            character_to_talk.voice_accent,
                            synth_options,
                            character_to_talk.advanced_voice_model,
                        )
            except Exception as e:
                utils.play_error_sound()
                error_text = f"Text-to-Speech Error: {e}"
                logging.log(29, error_text)
                return Sentence(
                    SentenceContent(
                        character_to_talk,
                        text,
                        content.sentence_type,
                        True,
                    ),
                    "",
                    0,
                    error_text,
                )

            self.__is_first_sentence = False

            try:
                duration = utils.get_audio_duration(audio_file)
            except (FileNotFoundError, wave.Error) as e:
                logging.error(
                    f"Could not get audio duration for {audio_file}: {e}"
                )
                return Sentence(
                    SentenceContent(
                        character_to_talk,
                        text,
                        content.sentence_type,
                        content.is_system_generated_sentence,
                        content.actions,
                    ),
                    audio_file,
                    0,
                )

            return Sentence(
                SentenceContent(
                    character_to_talk,
                    text,
                    content.sentence_type,
                    content.is_system_generated_sentence,
                    content.actions,
                ),
                audio_file,
                duration,
            )

    @utils.time_it
    def generate_response(
        self,
        messages: message_thread,
        characters: Characters,
        blocking_queue: SentenceQueue,
        actions: list[Action],
    ):
        """Generate an LLM response into the supplied SentenceQueue."""
        if not characters.last_added_character:
            return

        self.__is_generating = True
        asyncio.run(
            self.process_response(
                characters.last_added_character,
                blocking_queue,
                messages,
                characters,
                actions,
            )
        )

    @utils.time_it
    def stop_generation(self):
        """Stop generation and return only after generation has stopped."""
        self.__stop_generation.set()
        get_review_manager().abort()

        while self.__is_generating:
            time.sleep(0.01)

        self.__stop_generation.clear()

    # ===================== Response Review helpers =====================

    def _review_mode_enabled(self) -> bool:
        """Live-read the review toggle from config definitions."""
        try:
            return bool(
                self.__config.definitions.get_bool_value(
                    "response_review_enabled"
                )
            )
        except Exception:
            return bool(
                getattr(
                    self.__config, "response_review_enabled", False
                )
            )

    def _drop_last_sentences_settings(self) -> tuple[bool, int]:
        """Live-read trailing-sentence dropping settings."""
        try:
            enabled = bool(
                self.__config.definitions.get_bool_value(
                    "drop_last_sentences_enabled"
                )
            )
            count = int(
                self.__config.definitions.get_int_value(
                    "drop_last_sentences_count"
                )
            )
            return enabled and count > 0, max(0, count)
        except Exception:
            return False, 0

    def _build_parser_chain(
        self,
        characters: Characters,
        actions: list[Action],
        is_multi_npc: bool,
    ):
        """Build the normal parser chain and sentence accumulator."""
        max_response_sentences = (
            self.__config.max_response_sentences_single
            if not is_multi_npc
            else self.__config.max_response_sentences_multi
        )

        parser_chain: list[output_parser] = [
            change_character_parser(characters)
        ]

        if (
            self.__config.narration_handling
            != NarrationHandlingEnum.DEACTIVATE_HANDLING_OF_NARRATIONS
        ):
            parser_chain.append(
                narration_parser(
                    self.__config.narration_start_indicators,
                    self.__config.narration_end_indicators,
                    self.__config.speech_start_indicators,
                    self.__config.speech_end_indicators,
                )
            )

        parser_chain.extend(
            [
                sentence_end_parser(),
                actions_parser(actions),
                sentence_length_parser(
                    self.__config.number_words_tts
                ),
                max_count_sentences_parser(
                    max_response_sentences,
                    not characters.contains_player_character(),
                ),
            ]
        )

        cut_indicators: set[str] = set()
        for parser in parser_chain:
            for indicator in parser.get_cut_indicators():
                cut_indicators.add(indicator)

        return parser_chain, sentence_accumulator(
            list(cut_indicators)
        )

    def _contents_to_display_text(
        self,
        contents: list[SentenceContent],
        is_multi_npc: bool,
    ) -> str:
        """Build Response Review textbox text from parsed contents."""
        try:
            narr_start, narr_end = (
                self.__config.get_narration_indicators()
            )
        except Exception:
            narr_start, narr_end = "*", "*"

        lines: list[str] = []
        for content in contents:
            text = (content.text or "").strip()
            if not text:
                continue

            if content.sentence_type == SentenceTypeEnum.NARRATION:
                text = f"{narr_start}{text}{narr_end}"

            if is_multi_npc and content.speaker:
                lines.append(f"{content.speaker.name}: {text}")
            else:
                lines.append(text)

        return "\n".join(lines)

    def _reparse_review_text(
        self,
        edited_text: str,
        active_character: Character,
        characters: Characters,
        actions: list[Action],
        is_multi_npc: bool,
    ) -> list[SentenceContent]:
        """Reparse edited review text through the normal parser chain."""
        try:
            parser_chain, accumulator = self._build_parser_chain(
                characters, actions, is_multi_npc
            )
            settings = sentence_generation_settings(active_character)

            if (
                not is_multi_npc
                and active_character
                and not active_character.is_player_character
            ):
                accumulator.accumulate(
                    f"{active_character.name}: "
                )

            text = edited_text.strip()
            if (
                text
                and text[-1]
                not in set(self.__end_of_sentence_chars)
                | {")", "]", "*", '"'}
            ):
                text += "."

            accumulator.accumulate(text)

            results: list[SentenceContent] = []
            parsed: SentenceContent | None = None
            pending: SentenceContent | None = None

            while accumulator.has_next_sentence():
                current = accumulator.get_next_sentence()
                parsed = None

                for parser in parser_chain:
                    if not parsed:
                        parsed, current = parser.cut_sentence(
                            current, settings
                        )
                    if parsed:
                        parsed, pending = (
                            parser.modify_sentence_content(
                                parsed, pending, settings
                            )
                        )
                    if settings.stop_generation:
                        break

                if settings.stop_generation:
                    break

                accumulator.refuse(current)

                if parsed:
                    results.append(parsed)
                    parsed = None

            if parsed:
                results.append(parsed)
            if pending:
                results.append(pending)

            return results
        except Exception as e:
            logging.error(
                "Review re-parse failed, falling back to plain text: "
                f"{e}"
            )
            if edited_text.strip():
                return [
                    SentenceContent(
                        active_character,
                        edited_text,
                        SentenceTypeEnum.SPEECH,
                        False,
                    )
                ]
            return []

    @utils.time_it
    async def process_response(
        self,
        active_character: Character,
        blocking_queue: SentenceQueue,
        messages: message_thread,
        characters: Characters,
        actions: list[Action],
    ):
        """Stream, parse, optionally review/drop, and synthesize a response."""
        is_multi_npc = characters.contains_multiple_npcs()
        max_retries = 5

        review_manager = get_review_manager()
        review_mode = self._review_mode_enabled()

        # Repeats only when Response Review requests regeneration.
        while True:
            raw_response: str = ""
            first_token = True
            parsed_sentence: SentenceContent | None = None
            pending_sentence: SentenceContent | None = None
            retries = 0
            regenerate = False
            review_contents: list[SentenceContent] = []
            tail_dropper: TailSentenceDropper | None = None
            history_was_trimmed = False

            self.__is_first_sentence = True
            self.__higgs_delivery.reset()
            self.__higgs_delivery_speaker = None

            parser_chain, accumulator = self._build_parser_chain(
                characters, actions, is_multi_npc
            )

            def emit_now(content: SentenceContent) -> None:
                """Send finalized content to review, history, or TTS."""
                if review_mode:
                    review_contents.append(content)
                    return

                if (
                    content.sentence_type
                    == SentenceTypeEnum.NARRATION
                    and self.__config.narration_handling
                    == NarrationHandlingEnum.CUT_NARRATIONS
                ):
                    blocking_queue.put(Sentence(content, "", 0))
                    logging.debug(
                        "Queued cut narration for history: "
                        f"{content.text[:50]}..."
                    )
                    return

                blocking_queue.put(self.generate_sentence(content))

            def accept_content(content: SentenceContent) -> None:
                """Apply live trailing-drop settings before emission."""
                nonlocal tail_dropper

                drop_enabled, drop_count = (
                    self._drop_last_sentences_settings()
                )

                if drop_enabled:
                    if tail_dropper is None:
                        tail_dropper = TailSentenceDropper(
                            drop_count, is_multi_npc
                        )
                    else:
                        tail_dropper.update_count(drop_count)

                    for ready_content in tail_dropper.push(content):
                        emit_now(ready_content)
                    return

                # If disabled mid-response, flush everything without dropping.
                if tail_dropper is not None:
                    for ready_content in tail_dropper.finish(
                        drop=False
                    ):
                        emit_now(ready_content)
                    tail_dropper = None

                emit_now(content)

            def finish_tail_dropping() -> None:
                """Flush the tail at normal end-of-generation."""
                nonlocal tail_dropper, history_was_trimmed

                if tail_dropper is None:
                    return

                drop_enabled, drop_count = (
                    self._drop_last_sentences_settings()
                )
                tail_dropper.update_count(drop_count)

                for ready_content in tail_dropper.finish(
                    drop=drop_enabled
                ):
                    emit_now(ready_content)

                if drop_enabled and tail_dropper.dropped_any:
                    history_was_trimmed = True

                tail_dropper = None

            # Local prefix injection keeps single-NPC parsing aligned with
            # multi-NPC speaker parsing without using an LLM prefill.
            if (
                not is_multi_npc
                and active_character
                and not active_character.is_player_character
            ):
                accumulator.accumulate(f"{active_character.name}: ")
                logging.debug(
                    "Injected NPC name prefix into stream: "
                    f"'{active_character.name}: '"
                )

            self.__logged_tts_characters.clear()

            try:
                current_sentence: str = ""
                settings = sentence_generation_settings(
                    active_character
                )

                selected_client_for_request: AIClient | None = None
                selected_multi_client_for_request: AIClient | None = None

                selector: RandomLLMSelector = getattr(
                    self,
                    "_ChatManager__random_selector",
                    None,
                ) or RandomLLMSelector()
                self.__random_selector = selector

                if (
                    not is_multi_npc
                    and hasattr(
                        self.__config,
                        "random_llm_one_on_one_per_request_enabled",
                    )
                    and self.__config.random_llm_one_on_one_per_request_enabled
                ):
                    try:
                        selection = (
                            selector.select_random_llm_from_one_on_one_pool(
                                config=self.__config,
                                fallback_service=self.__config.llm_api,
                                fallback_model=self.__config.llm,
                                fallback_params=(
                                    self.__config.llm_params or {}
                                ),
                                fallback_token_count=(
                                    self.__config.custom_token_count
                                ),
                            )
                        )

                        if selection is not None:
                            profile_status = (
                                "with profile"
                                if selection.from_profile
                                else "without profile"
                            )

                            if (
                                selection.service
                                == self.__config.llm_api
                                and selection.model
                                == self.__config.llm
                                and selection.parameters
                                == (self.__config.llm_params or {})
                            ):
                                selected_client_for_request = (
                                    self.__client
                                )
                                logging.info(
                                    "Using per-request randomly selected "
                                    "LLM for one-on-one: "
                                    f"{selection.service}/"
                                    f"{selection.model} "
                                    f"({profile_status}) - reusing "
                                    "default client"
                                )
                            else:
                                selected_client_for_request = (
                                    self._get_or_create_random_client(
                                        selection
                                    )
                                )
                                logging.info(
                                    "Using per-request randomly selected "
                                    "LLM for one-on-one: "
                                    f"{selection.service}/"
                                    f"{selection.model} "
                                    f"({profile_status})"
                                )
                    except Exception as e:
                        logging.error(
                            "Per-request random LLM selection failed, "
                            "falling back to configured/default client: "
                            f"{e}"
                        )
                        selected_client_for_request = None

                elif (
                    is_multi_npc
                    and hasattr(
                        self.__config,
                        "random_llm_multi_npc_per_request_enabled",
                    )
                    and self.__config.random_llm_multi_npc_per_request_enabled
                ):
                    try:
                        selection_multi = (
                            selector.select_random_llm_from_multi_npc_pool(
                                config=self.__config,
                                fallback_service=(
                                    self.__config.multi_npc_llm_api
                                ),
                                fallback_model=(
                                    self.__config.multi_npc_llm
                                ),
                                fallback_params=(
                                    self.__config.multi_npc_llm_params
                                    or {}
                                ),
                                fallback_token_count=(
                                    self.__config.multi_npc_custom_token_count
                                ),
                            )
                        )

                        if selection_multi is not None:
                            profile_status = (
                                "with profile"
                                if selection_multi.from_profile
                                else "without profile"
                            )

                            if (
                                selection_multi.service
                                == self.__config.multi_npc_llm_api
                                and selection_multi.model
                                == self.__config.multi_npc_llm
                                and selection_multi.parameters
                                == (
                                    self.__config.multi_npc_llm_params
                                    or {}
                                )
                            ):
                                selected_multi_client_for_request = (
                                    self.__multi_npc_client
                                )
                                logging.info(
                                    "Using per-request randomly selected "
                                    "LLM for multi-NPC: "
                                    f"{selection_multi.service}/"
                                    f"{selection_multi.model} "
                                    f"({profile_status}) - reusing "
                                    "multi-NPC client"
                                )
                            else:
                                selected_multi_client_for_request = (
                                    self._get_or_create_random_client(
                                        selection_multi
                                    )
                                )
                                logging.info(
                                    "Using per-request randomly selected "
                                    "LLM for multi-NPC: "
                                    f"{selection_multi.service}/"
                                    f"{selection_multi.model} "
                                    f"({profile_status})"
                                )
                    except Exception as e:
                        logging.error(
                            "Per-request random LLM selection for multi-NPC "
                            "failed, falling back to configured/default "
                            f"client: {e}"
                        )
                        selected_multi_client_for_request = None

                while retries < max_retries:
                    try:
                        start_time = time.time()
                        last_used_client: AIClient = self.__client

                        if is_multi_npc:
                            if (
                                selected_multi_client_for_request
                                is not None
                            ):
                                current_client = (
                                    selected_multi_client_for_request
                                )
                            elif self.__multi_npc_client:
                                current_client = (
                                    self.__multi_npc_client
                                )
                            else:
                                current_client = self.__client
                        else:
                            if selected_client_for_request is not None:
                                current_client = (
                                    selected_client_for_request
                                )
                            else:
                                per_char_client = (
                                    self._get_per_character_client(
                                        active_character
                                    )
                                )
                                current_client = (
                                    per_char_client
                                    if per_char_client != self.__client
                                    else self.__client
                                )

                        last_used_client = current_client

                        if (
                            self.__config.vision_enabled
                            and self.__vision_client
                        ):
                            try:
                                existing_image_client = getattr(
                                    current_client,
                                    "_image_client",
                                    None,
                                )
                                if (
                                    existing_image_client is None
                                    or existing_image_client
                                    is not self.__vision_client
                                ):
                                    current_client._image_client = (
                                        self.__vision_client
                                    )
                            except Exception as e:
                                logging.warning(
                                    "Could not attach vision client to "
                                    f"selected LLM client: {e}"
                                )

                        if hasattr(current_client, "model_name"):
                            logging.info(
                                f"[LLM: {current_client.model_name}]"
                            )
                        else:
                            logging.info(
                                "[LLM: "
                                f"{type(current_client).__name__}]"
                            )

                        async for content in current_client.streaming_call(
                            messages=messages,
                            is_multi_npc=is_multi_npc,
                        ):
                            if self.__stop_generation.is_set():
                                break
                            if not content:
                                continue

                            if first_token:
                                logging.log(
                                    self.loglevel,
                                    "LLM took "
                                    f"{round(time.time() - start_time, 5)} "
                                    "seconds to respond",
                                )
                                first_token = False

                            raw_response += content
                            accumulator.accumulate(content)

                            while accumulator.has_next_sentence():
                                current_sentence = (
                                    accumulator.get_next_sentence()
                                )
                                parsed_sentence = None

                                for parser in parser_chain:
                                    if not parsed_sentence:
                                        (
                                            parsed_sentence,
                                            current_sentence,
                                        ) = parser.cut_sentence(
                                            current_sentence,
                                            settings,
                                        )

                                    if parsed_sentence:
                                        (
                                            parsed_sentence,
                                            pending_sentence,
                                        ) = parser.modify_sentence_content(
                                            parsed_sentence,
                                            pending_sentence,
                                            settings,
                                        )

                                    if settings.stop_generation:
                                        break

                                if settings.stop_generation:
                                    break

                                accumulator.refuse(current_sentence)

                                if parsed_sentence:
                                    accept_content(parsed_sentence)
                                    parsed_sentence = None

                            if settings.stop_generation:
                                break

                        # Streaming completed without an API exception.
                        break

                    except Exception as e:
                        retries += 1
                        utils.play_error_sound()
                        logging.error(f"LLM API Error: {e}")

                        error_response = (
                            "I can't find the right words at the moment."
                        )
                        new_sentence = self.generate_sentence(
                            SentenceContent(
                                active_character,
                                error_response,
                                SentenceTypeEnum.SPEECH,
                                True,
                            )
                        )
                        blocking_queue.put(new_sentence)

                        if new_sentence.error_message:
                            break

                        if retries >= max_retries:
                            logging.log(
                                self.loglevel,
                                f"Max retries reached ({max_retries}).",
                            )
                            break

                        logging.log(
                            self.loglevel,
                            "Retrying connection to API...",
                        )
                        time.sleep(5)

            except Exception as e:
                utils.play_error_sound()

                if isinstance(e, APIConnectionError):
                    if (
                        hasattr(e, "code")
                        and e.code in [401, "invalid_api_key"]
                    ):
                        logging.error(
                            "Invalid API key. Please ensure you have "
                            "selected the right model for your service "
                            "(OpenAI / OpenRouter) via the 'model' setting "
                            "in MantellaSoftware/config.ini. If you are "
                            "instead trying to connect to a local model, "
                            "please ensure the service is running."
                        )
                    elif isinstance(e, UnboundLocalError):
                        logging.error(
                            "No voice file generated for voice line. "
                            "Please check your TTS service for errors. "
                            "The reason for this error is often because "
                            "a voice model could not be found."
                        )
                    else:
                        logging.error(f"LLM API Error: {e}")
                else:
                    logging.error(f"LLM API Error: {e}")

            finally:
                was_user_interrupted = (
                    self.__stop_generation.is_set()
                )

                if not was_user_interrupted:
                    if parsed_sentence:
                        accept_content(parsed_sentence)
                        parsed_sentence = None

                    if pending_sentence:
                        accept_content(pending_sentence)
                        pending_sentence = None

                    # Only a normally completed response applies the final
                    # trailing drop. Interrupted buffered text is discarded.
                    finish_tail_dropping()
                else:
                    if parsed_sentence or pending_sentence:
                        logging.debug(
                            "Interrupt: discarding partial content "
                            f"(parsed={parsed_sentence is not None}, "
                            f"pending={pending_sentence is not None})"
                        )

                    # Anything still held only for tail-dropping was never
                    # played and must not leak into history.
                    tail_dropper = None

                try:
                    token_counter_client = (
                        last_used_client
                        if "last_used_client" in locals()
                        and last_used_client
                        else self.__client
                    )
                    logging.log(
                        23,
                        "Full raw response "
                        f"({token_counter_client.get_count_tokens(raw_response)} "
                        f"tokens): {raw_response.strip()}",
                    )
                except Exception:
                    logging.log(
                        23,
                        f"Full raw response: {raw_response.strip()}",
                    )

                raw_for_history = raw_response.strip()
                if getattr(
                    self.__config, "higgs_tag_mode", "off"
                ) in ("clean history", "off"):
                    raw_for_history = strip_higgs_tags(
                        raw_for_history
                    )

                # Raw text contains unplayed interrupted text and dropped
                # sentences. Conversation must rebuild the committed prefix.
                if was_user_interrupted or history_was_trimmed:
                    raw_for_history = ""

                # ===================== REVIEW GATE =====================
                if (
                    review_mode
                    and not was_user_interrupted
                    and review_contents
                ):
                    display_text = self._contents_to_display_text(
                        review_contents, is_multi_npc
                    )
                    logging.log(
                        self.loglevel,
                        "Response held for review (confirm / regenerate / "
                        "discard via hotkeys or the Response Review tab)",
                    )
                    decision = review_manager.hold_for_review(
                        display_text,
                        active_character.name
                        if active_character
                        else "",
                    )

                    if decision == ReviewDecision.REGENERATE:
                        regenerate = True
                        logging.log(
                            self.loglevel,
                            "Review: response rejected — regenerating...",
                        )

                    elif decision == ReviewDecision.CONFIRM:
                        final_contents = review_contents
                        edited = review_manager.edited_text

                        if (
                            edited
                            and edited.strip()
                            and edited.strip()
                            != display_text.strip()
                        ):
                            logging.log(
                                self.loglevel,
                                "Review: response was edited — "
                                "re-parsing before TTS",
                            )
                            reparsed = self._reparse_review_text(
                                edited,
                                active_character,
                                characters,
                                actions,
                                is_multi_npc,
                            )
                            if reparsed:
                                final_contents = reparsed
                                raw_for_history = ""

                        for content in final_contents:
                            if (
                                content.sentence_type
                                == SentenceTypeEnum.NARRATION
                                and self.__config.narration_handling
                                == NarrationHandlingEnum.CUT_NARRATIONS
                            ):
                                blocking_queue.put(
                                    Sentence(content, "", 0)
                                )
                                logging.debug(
                                    "Queued cut narration for history: "
                                    f"{content.text[:50]}..."
                                )
                            else:
                                blocking_queue.put(
                                    self.generate_sentence(content)
                                )

                    else:
                        # PLAYER_TURN or ABORT: nothing was sent to TTS.
                        raw_for_history = ""
                        if decision == ReviewDecision.PLAYER_TURN:
                            logging.log(
                                self.loglevel,
                                "Review: response deleted — "
                                "returning to player turn",
                            )
                # =================== END REVIEW GATE ===================

                if not regenerate:
                    blocking_queue.raw_response = raw_for_history
                    blocking_queue.response_speaker_name = (
                        active_character.name
                        if active_character
                        else ""
                    )
                    blocking_queue.response_is_multi_npc = (
                        is_multi_npc
                    )
                    blocking_queue.is_more_to_come = False

                    # Wake a game request that may already be waiting.
                    blocking_queue.put(
                        Sentence(
                            SentenceContent(
                                active_character,
                                "",
                                SentenceTypeEnum.SPEECH,
                                True,
                            ),
                            "",
                            0,
                        )
                    )
                    self.__is_generating = False

            if not regenerate:
                break
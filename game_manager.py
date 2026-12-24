import logging
from typing import Any, Hashable
import regex
import time
import threading

try:
    import keyboard
    KEYBOARD_AVAILABLE = True
except ImportError:
    KEYBOARD_AVAILABLE = False
    logging.warning(
        "keyboard library not available - keyboard conversation controls "
        "disabled. Install with: pip install keyboard"
    )

from src.config.definitions.llm_definitions import NarrationHandlingEnum
from src.llm.summary_client import SummaryLLMCLient
from src.games.equipment import Equipment, EquipmentItem
from src.games.external_character_info import external_character_info
from src.games.gameable import Gameable
from src.llm.sentence import Sentence
from src.output_manager import ChatManager
from src.remember.remembering import Remembering
from src.remember.summaries import Summaries
from src.config.config_loader import ConfigLoader
from src.llm.llm_client import LLMClient
from src.conversation.conversation import Conversation
from src.conversation.context import context as Context
from src.character_manager import Character
import src.utils as utils
from src.http.communication_constants import (
    communication_constants as comm_consts,
)
from src.stt import Transcriber
from src.config.definitions.game_definitions import GameEnum
from src.games.fallout4 import Fallout4
from src.games.skyrim import Skyrim
from src.llm.sonnet_cache_connector import SonnetCacheConnector


class CharacterDoesNotExist(Exception):
    """Raised when an NPC cannot be found in the character CSV."""
    pass


class GameStateManager:
    TOKEN_LIMIT_PERCENT: float = 0.45
    WORLD_ID_CLEANSE_REGEX: regex.Pattern = regex.compile(
        "[^A-Za-z0-9]+"
    )

    @utils.time_it
    def __init__(
        self,
        game: Gameable,
        chat_manager: ChatManager,
        config: ConfigLoader,
        language_info: dict[Hashable, str],
        client: LLMClient,
        summary_client: SummaryLLMCLient,
        stt_api_file: str,
        api_file: str,
    ):
        self.__game: Gameable = game
        self.__config: ConfigLoader = config
        self.__language_info: dict[Hashable, str] = language_info
        self.__client: LLMClient = client
        self.__chat_manager: ChatManager = chat_manager

        # Create separate LLM client for summaries if different settings
        # are configured.
        from src.llm.client_base import ClientBase
        from src.llm.key_file_resolver import key_file_resolver

        if (
            config.summary_llm_api != config.llm_api
            or config.summary_llm != config.llm
            or config.summary_llm_params != config.llm_params
            or config.summary_custom_token_count
            != config.custom_token_count
        ):
            summary_secret_key_files = (
                key_file_resolver.get_key_files_for_service(
                    config.summary_llm_api, api_file
                )
            )

            summary_llm_params = config.summary_llm_params

            if config.apply_profile_summaries:
                try:
                    from src.model_profile_manager import (
                        ModelProfileManager,
                    )

                    profile_manager = ModelProfileManager()
                    summary_llm_params = (
                        profile_manager.apply_profile_to_params(
                            service=config.summary_llm_api,
                            model=config.summary_llm,
                            fallback_params=(
                                config.summary_llm_params
                            ),
                        )
                    )

                    has_profile = profile_manager.has_profile(
                        config.summary_llm_api,
                        config.summary_llm,
                    )

                    if has_profile:
                        logging.info(
                            "Applied profile for summaries: "
                            f"{config.summary_llm_api}/"
                            f"{config.summary_llm}"
                        )
                        logging.info(
                            "Summary Profile Parameters: "
                            f"{summary_llm_params}"
                        )
                    else:
                        logging.info(
                            "No profile found for summaries "
                            f"{config.summary_llm_api}/"
                            f"{config.summary_llm}, using manual "
                            f"parameters: {summary_llm_params}"
                        )
                except Exception as e:
                    logging.error(
                        f"Error applying profile for summaries: {e}"
                    )
                    summary_llm_params = (
                        config.summary_llm_params
                    )
            else:
                logging.info(
                    "Summary Parameters (manual): "
                    f"{summary_llm_params}"
                )

            summary_client = ClientBase(
                config.summary_llm_api,
                config.summary_llm,
                summary_llm_params,
                config.summary_custom_token_count,
                summary_secret_key_files,
            )

        elif config.apply_profile_summaries:
            summary_secret_key_files = (
                key_file_resolver.get_key_files_for_service(
                    config.llm_api, api_file
                )
            )

            summary_llm_params = config.llm_params

            try:
                from src.model_profile_manager import (
                    ModelProfileManager,
                )

                profile_manager = ModelProfileManager()
                summary_llm_params = (
                    profile_manager.apply_profile_to_params(
                        service=config.llm_api,
                        model=config.llm,
                        fallback_params=config.llm_params,
                    )
                )

                has_profile = profile_manager.has_profile(
                    config.llm_api, config.llm
                )

                if has_profile:
                    logging.info(
                        "Applied profile for summaries "
                        "(same model as main): "
                        f"{config.llm_api}/{config.llm}"
                    )
                    logging.info(
                        "Summary Profile Parameters "
                        "(same model as main): "
                        f"{summary_llm_params}"
                    )
                else:
                    logging.info(
                        "No profile found for summaries "
                        f"{config.llm_api}/{config.llm}, using manual "
                        f"parameters: {summary_llm_params}"
                    )
            except Exception as e:
                logging.error(
                    f"Error applying profile for summaries: {e}"
                )
                summary_llm_params = config.llm_params

            summary_client = ClientBase(
                config.llm_api,
                config.llm,
                summary_llm_params,
                config.custom_token_count,
                summary_secret_key_files,
            )
        else:
            summary_client = None

        # Create separate multi-NPC client when required.
        if (
            config.multi_npc_llm_api != config.llm_api
            or config.multi_npc_llm != config.llm
            or config.multi_npc_llm_params != config.llm_params
            or config.multi_npc_custom_token_count
            != config.custom_token_count
        ):
            multi_npc_secret_key_files = (
                key_file_resolver.get_key_files_for_service(
                    config.multi_npc_llm_api, api_file
                )
            )

            multi_npc_llm_params = config.multi_npc_llm_params

            if config.apply_profile_multi_npc:
                try:
                    from src.model_profile_manager import (
                        ModelProfileManager,
                    )

                    profile_manager = ModelProfileManager()
                    multi_npc_llm_params = (
                        profile_manager.apply_profile_to_params(
                            service=config.multi_npc_llm_api,
                            model=config.multi_npc_llm,
                            fallback_params=(
                                config.multi_npc_llm_params
                            ),
                        )
                    )

                    has_profile = profile_manager.has_profile(
                        config.multi_npc_llm_api,
                        config.multi_npc_llm,
                    )

                    if has_profile:
                        logging.info(
                            "Applied profile for multi-NPC "
                            "conversations: "
                            f"{config.multi_npc_llm_api}/"
                            f"{config.multi_npc_llm}"
                        )
                        logging.info(
                            "Multi-NPC Profile Parameters: "
                            f"{multi_npc_llm_params}"
                        )
                    else:
                        logging.info(
                            "No profile found for multi-NPC "
                            f"{config.multi_npc_llm_api}/"
                            f"{config.multi_npc_llm}, using manual "
                            f"parameters: {multi_npc_llm_params}"
                        )
                except Exception as e:
                    logging.error(
                        "Error applying profile for multi-NPC "
                        f"conversations: {e}"
                    )
                    multi_npc_llm_params = (
                        config.multi_npc_llm_params
                    )
            else:
                logging.info(
                    "Multi-NPC Parameters (manual): "
                    f"{multi_npc_llm_params}"
                )

            multi_npc_client = ClientBase(
                config.multi_npc_llm_api,
                config.multi_npc_llm,
                multi_npc_llm_params,
                config.multi_npc_custom_token_count,
                multi_npc_secret_key_files,
            )
            self._attach_sonnet_cache(
                multi_npc_client,
                config,
                "multi-NPC client (diff settings)",
            )

        elif config.apply_profile_multi_npc:
            multi_npc_secret_key_files = (
                key_file_resolver.get_key_files_for_service(
                    config.llm_api, api_file
                )
            )

            multi_npc_llm_params = config.llm_params

            try:
                from src.model_profile_manager import (
                    ModelProfileManager,
                )

                profile_manager = ModelProfileManager()
                multi_npc_llm_params = (
                    profile_manager.apply_profile_to_params(
                        service=config.llm_api,
                        model=config.llm,
                        fallback_params=config.llm_params,
                    )
                )

                has_profile = profile_manager.has_profile(
                    config.llm_api, config.llm
                )

                if has_profile:
                    logging.info(
                        "Applied profile for multi-NPC "
                        "conversations (same model as main): "
                        f"{config.llm_api}/{config.llm}"
                    )
                    logging.info(
                        "Multi-NPC Profile Parameters "
                        "(same model as main): "
                        f"{multi_npc_llm_params}"
                    )
                else:
                    logging.info(
                        "No profile found for multi-NPC "
                        f"{config.llm_api}/{config.llm}, using manual "
                        f"parameters: {multi_npc_llm_params}"
                    )
            except Exception as e:
                logging.error(
                    "Error applying profile for multi-NPC "
                    f"conversations: {e}"
                )
                multi_npc_llm_params = config.llm_params

            multi_npc_client = ClientBase(
                config.llm_api,
                config.llm,
                multi_npc_llm_params,
                config.custom_token_count,
                multi_npc_secret_key_files,
            )
            self._attach_sonnet_cache(
                multi_npc_client,
                config,
                "multi-NPC client (profiled main settings)",
            )
        else:
            multi_npc_client = None

        chat_manager.update_multi_npc_client(multi_npc_client)
        chat_manager.clear_per_character_client_cache()

        self.__rememberer: Remembering = Summaries(
            game,
            config,
            client,
            language_info["language"],
            summary_client,
        )

        self.__talk: Conversation | None = None
        self.__mic_input: bool = False
        self.__mic_ptt: bool = False
        self.__stt_api_file: str = stt_api_file
        self.__api_file: str = api_file
        self.__stt: Transcriber | None = None
        self.__first_line: bool = True
        self.__automatic_greeting: bool = (
            config.automatic_greeting
        )
        self.__conv_has_narrator: bool = (
            config.narration_handling
            == NarrationHandlingEnum.USE_NARRATOR
        )
        self.__should_reload: bool = False

        # Z+Enter undo monitor.
        self.__undo_thread: threading.Thread | None = None
        self.__undo_running: bool = False

        # Response Review hotkey monitor.
        self.__review_thread: threading.Thread | None = None
        self.__review_running: bool = False

        # Conversation Controls hotkey monitor.
        self.__controls_thread: threading.Thread | None = None
        self.__controls_running: bool = False

    @property
    def game(self) -> Gameable:
        """Get the current game instance."""
        return self.__game

    def _attach_sonnet_cache(
        self,
        client: Any,
        config: ConfigLoader,
        client_context: str,
    ) -> None:
        """Attach the Sonnet cache connector when applicable."""
        if not client or not getattr(
            config, "sonnet_prompt_caching_enabled", False
        ):
            return

        try:
            client._sonnet_cache_connector = (
                SonnetCacheConnector(True)
            )
        except Exception as e:
            logging.debug(
                "Failed to attach Sonnet cache connector to "
                f"{client_context}: {e}"
            )

    # ============================================================
    # Z+Enter Undo Feature
    # ============================================================

    def _start_undo_monitor(self):
        """Start monitoring Z+Enter hold for undo."""
        if not KEYBOARD_AVAILABLE:
            logging.info(
                "Undo hotkey (Z+Enter) not available - "
                "keyboard library not installed"
            )
            return

        if self.__undo_running:
            return

        self.__undo_running = True
        self.__undo_thread = threading.Thread(
            target=self._undo_monitor_loop,
            daemon=True,
            name="UndoMonitor",
        )
        self.__undo_thread.start()
        logging.info(
            "Undo hotkey monitor started "
            "(hold Z+Enter for 3s to delete last response)"
        )

    def _stop_undo_monitor(self):
        """Stop the undo monitor thread."""
        self.__undo_running = False

        if self.__undo_thread:
            self.__undo_thread.join(timeout=2)
            self.__undo_thread = None
            logging.debug("Undo hotkey monitor stopped")

    def _undo_monitor_loop(self):
        """Delete one message for every three seconds Z+Enter is held."""
        undo_interval = 3.0
        hold_start_time: float | None = None
        last_delete_step: int = 0

        while self.__undo_running:
            try:
                both_held = (
                    keyboard.is_pressed("z")
                    and keyboard.is_pressed("enter")
                )

                if both_held:
                    if hold_start_time is None:
                        hold_start_time = time.time()
                        last_delete_step = 0
                        logging.debug(
                            "Undo hotkey: Z+Enter hold started"
                        )

                    elapsed = time.time() - hold_start_time
                    current_step = int(
                        elapsed // undo_interval
                    )

                    if current_step > last_delete_step:
                        last_delete_step = current_step
                        self._perform_undo()
                else:
                    if hold_start_time is not None:
                        logging.debug(
                            "Undo hotkey: Z+Enter released"
                        )

                    hold_start_time = None
                    last_delete_step = 0
            except Exception as e:
                logging.debug(f"Undo monitor tick error: {e}")

            time.sleep(0.1)

    def _perform_undo(self):
        """Delete the last response when undo is currently allowed."""
        if not self.__talk:
            logging.debug("Undo: no active conversation")
            return

        if not self.__talk.is_undo_allowed:
            logging.debug(
                "Undo: not in player turn — skipping "
                "(wait for NPC to finish speaking)"
            )
            return

        success, description = (
            self.__talk.delete_last_response()
        )

        if success:
            logging.log(28, f"✓ UNDO: {description}")
        else:
            logging.log(28, f"✗ UNDO: {description}")

    # ============================================================
    # Response Review Hotkeys
    # ============================================================

    def _start_review_monitor(self):
        """Start monitoring Response Review decision hotkeys."""
        if not KEYBOARD_AVAILABLE or self.__review_running:
            return

        self.__review_running = True
        self.__review_thread = threading.Thread(
            target=self._review_monitor_loop,
            daemon=True,
            name="ReviewHotkeys",
        )
        self.__review_thread.start()
        logging.debug(
            "Response review hotkey monitor started"
        )

    def _stop_review_monitor(self):
        """Stop the Response Review monitor thread."""
        self.__review_running = False

        if self.__review_thread:
            self.__review_thread.join(timeout=2)
            self.__review_thread = None
            logging.debug(
                "Response review hotkey monitor stopped"
            )

    def _get_review_hotkey(
        self, identifier: str, default: str
    ) -> str:
        """Live-read a configured hotkey."""
        try:
            value = (
                self.__config.definitions.get_string_value(
                    identifier
                )
                or ""
            ).strip().lower()
            return value or default
        except Exception:
            return default

    def _is_game_window_focused(self) -> bool:
        """Return True only for a focused Skyrim/Fallout window.

        Detection fails open so hotkeys continue working if Windows window
        inspection itself fails.
        """
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()

            if not hwnd:
                return False

            length = user32.GetWindowTextLengthW(hwnd)
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(
                hwnd, buffer, length + 1
            )
            title = buffer.value.lower()

            return (
                "skyrim" in title
                or "fallout" in title
            )
        except Exception:
            return True

    def _review_monitor_loop(self):
        """Resolve held responses through configurable hotkeys."""
        from src.review_manager import get_review_manager

        review_manager = get_review_manager()

        while self.__review_running:
            try:
                if (
                    KEYBOARD_AVAILABLE
                    and review_manager.is_pending
                    and self._is_game_window_focused()
                ):
                    if keyboard.is_pressed(
                        self._get_review_hotkey(
                            "response_review_confirm_key", "y"
                        )
                    ):
                        if review_manager.confirm():
                            logging.log(
                                28,
                                "✓ REVIEW: response confirmed — "
                                "sending to TTS",
                            )
                        time.sleep(0.5)

                    elif keyboard.is_pressed(
                        self._get_review_hotkey(
                            "response_review_regen_key", "u"
                        )
                    ):
                        if review_manager.regenerate():
                            logging.log(
                                28,
                                "✗ REVIEW: response rejected — "
                                "regenerating",
                            )
                        time.sleep(0.5)

                    elif keyboard.is_pressed(
                        self._get_review_hotkey(
                            "response_review_back_key", "o"
                        )
                    ):
                        if review_manager.send_back_to_player():
                            logging.log(
                                28,
                                "✗ REVIEW: response deleted — "
                                "back to player turn",
                            )
                        time.sleep(0.5)
            except Exception as e:
                logging.debug(
                    f"Review monitor tick error: {e}"
                )

            time.sleep(0.1)

    # ============================================================
    # Conversation Controls Hotkeys
    # ============================================================

    def _start_controls_monitor(self):
        """Start monitoring interrupt/manual-playback hotkeys."""
        if not KEYBOARD_AVAILABLE or self.__controls_running:
            return

        self.__controls_running = True
        self.__controls_thread = threading.Thread(
            target=self._controls_monitor_loop,
            daemon=True,
            name="ConversationControls",
        )
        self.__controls_thread.start()
        logging.debug(
            "Conversation controls hotkey monitor started"
        )

    def _stop_controls_monitor(self):
        """Stop the Conversation Controls monitor thread."""
        self.__controls_running = False

        if self.__controls_thread:
            self.__controls_thread.join(timeout=2)
            self.__controls_thread = None
            logging.debug(
                "Conversation controls hotkey monitor stopped"
            )

    def _get_control_bool(
        self, identifier: str, default: bool = False
    ) -> bool:
        """Live-read a Conversation Controls toggle."""
        try:
            return bool(
                self.__config.definitions.get_bool_value(
                    identifier
                )
            )
        except Exception:
            return default

    def _controls_monitor_loop(self):
        """Poll interrupt and manual-playback keys in game focus."""
        while self.__controls_running:
            try:
                talk = self.__talk

                if (
                    not KEYBOARD_AVAILABLE
                    or not talk
                    or not self._is_game_window_focused()
                ):
                    time.sleep(0.1)
                    continue

                if self._get_control_bool(
                    "interrupt_hotkey_enabled", True
                ):
                    interrupt_key = self._get_review_hotkey(
                        "interrupt_hotkey", "x"
                    )

                    if keyboard.is_pressed(interrupt_key):
                        talk.request_interrupt()
                        logging.log(
                            28,
                            "Interrupt requested: stopping generation "
                            "and discarding unplayed lines",
                        )
                        time.sleep(0.5)
                        continue

                if self._get_control_bool(
                    "manual_playback_enabled", False
                ):
                    next_key = self._get_review_hotkey(
                        "manual_next_line_key", "n"
                    )
                    previous_key = self._get_review_hotkey(
                        "manual_previous_line_key", "b"
                    )

                    if keyboard.is_pressed(previous_key):
                        talk.request_previous_line()
                        time.sleep(0.4)
                    elif keyboard.is_pressed(next_key):
                        talk.request_next_line()
                        time.sleep(0.4)
            except Exception as e:
                logging.debug(
                    "Conversation controls monitor tick error: "
                    f"{e}"
                )

            time.sleep(0.05)

    @utils.time_it
    def hot_swap_settings(
        self,
        game: Gameable,
        chat_manager: ChatManager,
        config: ConfigLoader,
        llm_client: LLMClient,
        secret_key_file: str,
        image_secret_key_file: str,
    ) -> bool:
        """Hot-swap settings without ending active conversations."""
        try:
            llm_client_success = (
                self.__client.hot_swap_settings(
                    config,
                    secret_key_file,
                    image_secret_key_file,
                )
            )

            if not llm_client_success:
                logging.warning(
                    "LLM client hot-swap failed, using new client"
                )
                self.__client = llm_client

            self.__game = game
            self.__config = config
            self.__chat_manager = chat_manager
            self.__automatic_greeting = (
                config.automatic_greeting
            )
            self.__conv_has_narrator = (
                config.narration_handling
                == NarrationHandlingEnum.USE_NARRATOR
            )

            from src.llm.client_base import ClientBase
            from src.llm.key_file_resolver import (
                key_file_resolver,
            )

            if (
                config.summary_llm_api != config.llm_api
                or config.summary_llm != config.llm
                or config.summary_llm_params
                != config.llm_params
                or config.summary_custom_token_count
                != config.custom_token_count
            ):
                summary_secret_key_files = (
                    key_file_resolver.get_key_files_for_service(
                        config.summary_llm_api,
                        secret_key_file,
                    )
                )

                summary_llm_params = (
                    config.summary_llm_params
                )

                if config.apply_profile_summaries:
                    try:
                        from src.model_profile_manager import (
                            ModelProfileManager,
                        )

                        profile_manager = ModelProfileManager()
                        summary_llm_params = (
                            profile_manager.apply_profile_to_params(
                                service=config.summary_llm_api,
                                model=config.summary_llm,
                                fallback_params=(
                                    config.summary_llm_params
                                ),
                            )
                        )

                        has_profile = (
                            profile_manager.has_profile(
                                config.summary_llm_api,
                                config.summary_llm,
                            )
                        )

                        if has_profile:
                            logging.info(
                                "Hot-swap: Applied profile for "
                                "summaries: "
                                f"{config.summary_llm_api}/"
                                f"{config.summary_llm}"
                            )
                            logging.info(
                                "Hot-swap Summary Profile "
                                f"Parameters: {summary_llm_params}"
                            )
                        else:
                            logging.info(
                                "Hot-swap: No profile found for "
                                "summaries "
                                f"{config.summary_llm_api}/"
                                f"{config.summary_llm}, using manual "
                                f"parameters: {summary_llm_params}"
                            )
                    except Exception as e:
                        logging.error(
                            "Error applying profile for summaries: "
                            f"{e}"
                        )
                        summary_llm_params = (
                            config.summary_llm_params
                        )
                else:
                    logging.info(
                        "Hot-swap Summary Parameters (manual): "
                        f"{summary_llm_params}"
                    )

                summary_client = ClientBase(
                    config.summary_llm_api,
                    config.summary_llm,
                    summary_llm_params,
                    config.summary_custom_token_count,
                    summary_secret_key_files,
                )

            elif config.apply_profile_summaries:
                summary_secret_key_files = (
                    key_file_resolver.get_key_files_for_service(
                        config.llm_api, secret_key_file
                    )
                )

                summary_llm_params = config.llm_params

                try:
                    from src.model_profile_manager import (
                        ModelProfileManager,
                    )

                    profile_manager = ModelProfileManager()
                    summary_llm_params = (
                        profile_manager.apply_profile_to_params(
                            service=config.llm_api,
                            model=config.llm,
                            fallback_params=config.llm_params,
                        )
                    )

                    has_profile = profile_manager.has_profile(
                        config.llm_api, config.llm
                    )

                    if has_profile:
                        logging.info(
                            "Hot-swap: Applied profile for summaries "
                            "(same model as main): "
                            f"{config.llm_api}/{config.llm}"
                        )
                        logging.info(
                            "Hot-swap Summary Profile Parameters "
                            "(same model as main): "
                            f"{summary_llm_params}"
                        )
                    else:
                        logging.info(
                            "Hot-swap: No profile found for summaries "
                            f"{config.llm_api}/{config.llm}, using "
                            f"manual parameters: {summary_llm_params}"
                        )
                except Exception as e:
                    logging.error(
                        f"Error applying profile for summaries: {e}"
                    )
                    summary_llm_params = config.llm_params

                summary_client = ClientBase(
                    config.llm_api,
                    config.llm,
                    summary_llm_params,
                    config.custom_token_count,
                    summary_secret_key_files,
                )
            else:
                summary_client = None

            if (
                config.multi_npc_llm_api != config.llm_api
                or config.multi_npc_llm != config.llm
                or config.multi_npc_llm_params
                != config.llm_params
                or config.multi_npc_custom_token_count
                != config.custom_token_count
            ):
                multi_npc_secret_key_files = (
                    key_file_resolver.get_key_files_for_service(
                        config.multi_npc_llm_api,
                        secret_key_file,
                    )
                )

                multi_npc_llm_params = (
                    config.multi_npc_llm_params
                )

                if config.apply_profile_multi_npc:
                    try:
                        from src.model_profile_manager import (
                            ModelProfileManager,
                        )

                        profile_manager = ModelProfileManager()
                        multi_npc_llm_params = (
                            profile_manager.apply_profile_to_params(
                                service=config.multi_npc_llm_api,
                                model=config.multi_npc_llm,
                                fallback_params=(
                                    config.multi_npc_llm_params
                                ),
                            )
                        )

                        has_profile = (
                            profile_manager.has_profile(
                                config.multi_npc_llm_api,
                                config.multi_npc_llm,
                            )
                        )

                        if has_profile:
                            logging.info(
                                "Hot-swap: Applied profile for "
                                "multi-NPC conversations: "
                                f"{config.multi_npc_llm_api}/"
                                f"{config.multi_npc_llm}"
                            )
                            logging.info(
                                "Hot-swap Multi-NPC Profile "
                                f"Parameters: {multi_npc_llm_params}"
                            )
                        else:
                            logging.info(
                                "Hot-swap: No profile found for "
                                "multi-NPC "
                                f"{config.multi_npc_llm_api}/"
                                f"{config.multi_npc_llm}, using "
                                "manual parameters: "
                                f"{multi_npc_llm_params}"
                            )
                    except Exception as e:
                        logging.error(
                            "Error applying profile for multi-NPC "
                            f"conversations: {e}"
                        )
                        multi_npc_llm_params = (
                            config.multi_npc_llm_params
                        )
                else:
                    logging.info(
                        "Hot-swap Multi-NPC Parameters (manual): "
                        f"{multi_npc_llm_params}"
                    )

                multi_npc_client = ClientBase(
                    config.multi_npc_llm_api,
                    config.multi_npc_llm,
                    multi_npc_llm_params,
                    config.multi_npc_custom_token_count,
                    multi_npc_secret_key_files,
                )
                self._attach_sonnet_cache(
                    multi_npc_client,
                    config,
                    "multi-NPC hot-swap client (diff settings)",
                )

            elif config.apply_profile_multi_npc:
                multi_npc_secret_key_files = (
                    key_file_resolver.get_key_files_for_service(
                        config.llm_api, secret_key_file
                    )
                )

                multi_npc_llm_params = config.llm_params

                try:
                    from src.model_profile_manager import (
                        ModelProfileManager,
                    )

                    profile_manager = ModelProfileManager()
                    multi_npc_llm_params = (
                        profile_manager.apply_profile_to_params(
                            service=config.llm_api,
                            model=config.llm,
                            fallback_params=config.llm_params,
                        )
                    )

                    has_profile = profile_manager.has_profile(
                        config.llm_api, config.llm
                    )

                    if has_profile:
                        logging.info(
                            "Hot-swap: Applied profile for multi-NPC "
                            "conversations (same model as main): "
                            f"{config.llm_api}/{config.llm}"
                        )
                        logging.info(
                            "Hot-swap Multi-NPC Profile Parameters "
                            "(same model as main): "
                            f"{multi_npc_llm_params}"
                        )
                    else:
                        logging.info(
                            "Hot-swap: No profile found for multi-NPC "
                            f"{config.llm_api}/{config.llm}, using "
                            f"manual parameters: "
                            f"{multi_npc_llm_params}"
                        )
                except Exception as e:
                    logging.error(
                        "Error applying profile for multi-NPC "
                        f"conversations: {e}"
                    )
                    multi_npc_llm_params = config.llm_params

                multi_npc_client = ClientBase(
                    config.llm_api,
                    config.llm,
                    multi_npc_llm_params,
                    config.custom_token_count,
                    multi_npc_secret_key_files,
                )
                self._attach_sonnet_cache(
                    multi_npc_client,
                    config,
                    "multi-NPC hot-swap client "
                    "(profiled main settings)",
                )
            else:
                multi_npc_client = None

            self.__rememberer = Summaries(
                game,
                config,
                self.__client,
                self.__language_info["language"],
                summary_client,
            )

            chat_manager.update_multi_npc_client(
                multi_npc_client
            )
            chat_manager.clear_per_character_client_cache()

            try:
                if self.__stt:
                    stt_in_place = False

                    if hasattr(
                        self.__stt, "hot_swap_settings"
                    ):
                        stt_in_place = (
                            self.__stt.hot_swap_settings(config)
                        )

                    if not stt_in_place:
                        was_listening = False

                        try:
                            was_listening = (
                                self.__stt.is_listening
                            )
                        except Exception:
                            was_listening = False

                        try:
                            self.__stt.stop_listening()
                        except Exception:
                            pass

                        self.__stt = Transcriber(
                            config,
                            self.__stt_api_file,
                            self.__api_file,
                        )

                        if was_listening:
                            logging.info(
                                "Rebuilt STT transcriber due to "
                                "hot-swap; listening will restart "
                                "on next tick."
                            )
            except Exception as e:
                logging.error(
                    f"Failed to hot-swap STT settings: {e}"
                )

            if self.__talk:
                conversation_client = self.__client

                try:
                    from src.random_llm_selector import (
                        RandomLLMSelector,
                    )

                    random_selector = RandomLLMSelector()

                    if config.random_llm_one_on_one_enabled:
                        llm_selection = (
                            random_selector
                            .select_random_llm_for_conversation(
                                conversation_type="one_on_one",
                                config=config,
                                fallback_service=config.llm_api,
                                fallback_model=config.llm,
                                fallback_params=config.llm_params,
                                fallback_token_count=(
                                    config.custom_token_count
                                ),
                            )
                        )

                        selected_secret_key_files = (
                            key_file_resolver
                            .get_key_files_for_service(
                                llm_selection.service,
                                secret_key_file,
                            )
                        )

                        conversation_client = ClientBase(
                            llm_selection.service,
                            llm_selection.model,
                            llm_selection.parameters,
                            llm_selection.token_count,
                            selected_secret_key_files,
                        )
                        self._attach_sonnet_cache(
                            conversation_client,
                            config,
                            "random one-on-one hot-swap client",
                        )

                        profile_status = (
                            "with profile"
                            if llm_selection.from_profile
                            else "without profile"
                        )
                        logging.info(
                            "Hot-swap: Using randomly selected LLM "
                            "for one-on-one conversation: "
                            f"{llm_selection.service}/"
                            f"{llm_selection.model} "
                            f"({profile_status})"
                        )

                    if config.random_llm_multi_npc_enabled:
                        multi_npc_selection = (
                            random_selector
                            .select_random_llm_for_conversation(
                                conversation_type="multi_npc",
                                config=config,
                                fallback_service=(
                                    config.multi_npc_llm_api
                                ),
                                fallback_model=(
                                    config.multi_npc_llm
                                ),
                                fallback_params=(
                                    config.multi_npc_llm_params
                                ),
                                fallback_token_count=(
                                    config.multi_npc_custom_token_count
                                ),
                            )
                        )

                        multi_npc_secret_key_files = (
                            key_file_resolver
                            .get_key_files_for_service(
                                multi_npc_selection.service,
                                secret_key_file,
                            )
                        )

                        multi_npc_conversation_client = ClientBase(
                            multi_npc_selection.service,
                            multi_npc_selection.model,
                            multi_npc_selection.parameters,
                            multi_npc_selection.token_count,
                            multi_npc_secret_key_files,
                        )
                        self._attach_sonnet_cache(
                            multi_npc_conversation_client,
                            config,
                            "random multi-NPC hot-swap client",
                        )

                        chat_manager.update_multi_npc_client(
                            multi_npc_conversation_client
                        )

                        profile_status = (
                            "with profile"
                            if multi_npc_selection.from_profile
                            else "without profile"
                        )
                        logging.info(
                            "Hot-swap: Using randomly selected LLM "
                            "for multi-NPC conversation: "
                            f"{multi_npc_selection.service}/"
                            f"{multi_npc_selection.model} "
                            f"({profile_status})"
                        )
                except Exception as e:
                    logging.error(
                        "Error in random LLM selection during "
                        f"hot-swap, using main client: {e}"
                    )
                    conversation_client = self.__client

                if conversation_client != self.__client:
                    chat_manager.update_primary_client(
                        conversation_client
                    )

                success = self.__talk.hot_swap_settings(
                    config=config,
                    llm_client=conversation_client,
                    chat_manager=chat_manager,
                    rememberer=self.__rememberer,
                    stt=self.__stt,
                )

                if not success:
                    return False

            logging.info(
                "GameStateManager hot-swap completed successfully"
            )
            return True
        except Exception as e:
            logging.error(
                f"GameStateManager hot-swap failed: {e}"
            )
            return False

    # ============================================================
    # Game request handling
    # ============================================================

    @utils.time_it
    def start_conversation(
        self, input_json: dict[str, Any]
    ) -> dict[str, Any]:
        if self.__talk:
            self.__talk.end()
            self.__talk = None

        world_id = "default"

        if input_json.__contains__(
            comm_consts.KEY_STARTCONVERSATION_WORLDID
        ):
            world_id = input_json[
                comm_consts.KEY_STARTCONVERSATION_WORLDID
            ]
            world_id = self.WORLD_ID_CLEANSE_REGEX.sub(
                "", world_id
            )

        if input_json.__contains__(
            comm_consts.KEY_INPUTTYPE
        ):
            self.process_stt_setup(input_json)

        context_for_conversation = Context(
            world_id,
            self.__config,
            self.__client,
            self.__rememberer,
            self.__language_info,
        )

        conversation_llm_client = self.__client

        try:
            from src.random_llm_selector import (
                RandomLLMSelector,
            )
            from src.llm.client_base import ClientBase
            from src.llm.key_file_resolver import (
                key_file_resolver,
            )

            random_selector = RandomLLMSelector()

            if self.__config.random_llm_one_on_one_enabled:
                llm_selection = (
                    random_selector
                    .select_random_llm_for_conversation(
                        conversation_type="one_on_one",
                        config=self.__config,
                        fallback_service=(
                            self.__config.llm_api
                        ),
                        fallback_model=self.__config.llm,
                        fallback_params=(
                            self.__config.llm_params
                        ),
                        fallback_token_count=(
                            self.__config.custom_token_count
                        ),
                    )
                )

                selected_secret_key_files = (
                    key_file_resolver.get_key_files_for_service(
                        llm_selection.service,
                        self.__api_file,
                    )
                )

                conversation_llm_client = ClientBase(
                    llm_selection.service,
                    llm_selection.model,
                    llm_selection.parameters,
                    llm_selection.token_count,
                    selected_secret_key_files,
                )
                self._attach_sonnet_cache(
                    conversation_llm_client,
                    self.__config,
                    "random one-on-one client",
                )

                profile_status = (
                    "with profile"
                    if llm_selection.from_profile
                    else "without profile"
                )
                logging.info(
                    "Using randomly selected LLM for one-on-one "
                    "conversation: "
                    f"{llm_selection.service}/"
                    f"{llm_selection.model} ({profile_status})"
                )

            if self.__config.random_llm_multi_npc_enabled:
                multi_npc_selection = (
                    random_selector
                    .select_random_llm_for_conversation(
                        conversation_type="multi_npc",
                        config=self.__config,
                        fallback_service=(
                            self.__config.multi_npc_llm_api
                        ),
                        fallback_model=(
                            self.__config.multi_npc_llm
                        ),
                        fallback_params=(
                            self.__config.multi_npc_llm_params
                        ),
                        fallback_token_count=(
                            self.__config
                            .multi_npc_custom_token_count
                        ),
                    )
                )

                multi_npc_secret_key_files = (
                    key_file_resolver.get_key_files_for_service(
                        multi_npc_selection.service,
                        self.__api_file,
                    )
                )

                multi_npc_conversation_client = ClientBase(
                    multi_npc_selection.service,
                    multi_npc_selection.model,
                    multi_npc_selection.parameters,
                    multi_npc_selection.token_count,
                    multi_npc_secret_key_files,
                )
                self._attach_sonnet_cache(
                    multi_npc_conversation_client,
                    self.__config,
                    "random multi-NPC client",
                )

                self.__chat_manager.update_multi_npc_client(
                    multi_npc_conversation_client
                )

                profile_status = (
                    "with profile"
                    if multi_npc_selection.from_profile
                    else "without profile"
                )
                logging.info(
                    "Using randomly selected LLM for multi-NPC "
                    "conversation: "
                    f"{multi_npc_selection.service}/"
                    f"{multi_npc_selection.model} "
                    f"({profile_status})"
                )
        except Exception as e:
            logging.error(
                "Error in random LLM selection, using default "
                f"clients: {e}"
            )
            conversation_llm_client = self.__client

        if conversation_llm_client != self.__client:
            self.__chat_manager.update_primary_client(
                conversation_llm_client
            )

        self.__talk = Conversation(
            context_for_conversation,
            self.__chat_manager,
            self.__rememberer,
            conversation_llm_client,
            self.__stt,
            self.__mic_input,
            self.__mic_ptt,
        )

        self.__update_context(input_json)
        self.__try_preload_voice_model()
        self.__talk.start_conversation()

        self._start_undo_monitor()
        self._start_review_monitor()
        self._start_controls_monitor()

        return {
            comm_consts.KEY_REPLYTYPE: (
                comm_consts
                .KEY_REPLYTTYPE_STARTCONVERSATIONCOMPLETED
            ),
            comm_consts.KEY_STARTCONVERSATION_USENARRATOR: (
                self.__conv_has_narrator
            ),
        }

    @utils.time_it
    def continue_conversation(
        self, input_json: dict[str, Any]
    ) -> dict[str, Any]:
        if not self.__talk:
            return self.error_message(
                "No running conversation."
            )

        if input_json.__contains__(
            comm_consts.KEY_INPUTTYPE
        ):
            self.process_stt_setup(input_json)

        if self.__should_reload:
            self.__talk.reload_conversation()
            self.__should_reload = False

        topic_info_id: int = int(
            input_json.get(
                comm_consts
                .KEY_CONTINUECONVERSATION_TOPICINFOFILE,
                1,
            )
        )

        self.__update_context(input_json)

        while True:
            reply_type, sentence_to_play = (
                self.__talk.continue_conversation()
            )

            if reply_type == comm_consts.KEY_REQUESTTYPE_TTS:
                reply = self.player_input(
                    {
                        "mantella_context": {},
                        "mantella_player_input": "",
                        "mantella_request_type": (
                            "mantella_player_input"
                        ),
                    }
                )
                self.__first_line = False
                continue

            reply: dict[str, Any] = {
                comm_consts.KEY_REPLYTYPE: reply_type
            }
            break

        if sentence_to_play:
            if not sentence_to_play.error_message:
                self.__game.prepare_sentence_for_game(
                    sentence_to_play,
                    self.__talk.context,
                    self.__config,
                    topic_info_id,
                    self.__first_line,
                )
                reply[
                    comm_consts.KEY_REPLYTYPE_NPCTALK
                ] = self.sentence_to_json(
                    sentence_to_play, topic_info_id
                )
                self.__first_line = False

                if (
                    comm_consts.ACTION_RELOADCONVERSATION
                    in sentence_to_play.actions
                ):
                    self.__should_reload = True
            else:
                self.__talk.end()
                return self.error_message(
                    sentence_to_play.error_message
                )

        return reply

    @utils.time_it
    def player_input(
        self, input_json: dict[str, Any]
    ) -> dict[str, Any]:
        if not self.__talk:
            return self.error_message(
                "No running conversation."
            )

        self.__first_line = True

        player_text: str = input_json.get(
            comm_consts.KEY_REQUESTTYPE_PLAYERINPUT, ""
        )
        self.__update_context(input_json)

        (
            updated_player_text,
            update_events,
            player_spoken_sentence,
        ) = self.__talk.process_player_input(player_text)

        if update_events:
            return {
                comm_consts.KEY_REPLYTYPE: (
                    comm_consts.KEY_REQUESTTYPE_TTS
                ),
                comm_consts.KEY_TRANSCRIBE: (
                    updated_player_text
                ),
            }

        cleaned_player_text = utils.clean_text(
            updated_player_text
        )
        npcs_in_conversation = (
            self.__talk.context.npcs_in_conversation
        )

        if not npcs_in_conversation.contains_multiple_npcs():
            for action in self.__config.actions:
                if (
                    action.keyword.lower()
                    == cleaned_player_text.lower()
                    and npcs_in_conversation
                    .last_added_character
                ):
                    return {
                        comm_consts.KEY_REPLYTYPE: (
                            comm_consts.KEY_REPLYTYPE_NPCACTION
                        ),
                        comm_consts.KEY_REPLYTYPE_NPCACTION: {
                            "mantella_actor_speaker": (
                                npcs_in_conversation
                                .last_added_character.name
                            ),
                            "mantella_actor_actions": [
                                action.identifier
                            ],
                        },
                    }

        if player_spoken_sentence:
            topic_info_id: int = int(
                input_json.get(
                    comm_consts
                    .KEY_CONTINUECONVERSATION_TOPICINFOFILE,
                    1,
                )
            )
            self.__game.prepare_sentence_for_game(
                player_spoken_sentence,
                self.__talk.context,
                self.__config,
                topic_info_id,
                self.__first_line,
            )
            self.__first_line = False

            return {
                comm_consts.KEY_REPLYTYPE: (
                    comm_consts.KEY_REPLYTYPE_NPCTALK
                ),
                comm_consts.KEY_REPLYTYPE_NPCTALK: (
                    self.sentence_to_json(
                        player_spoken_sentence,
                        topic_info_id,
                    )
                ),
            }

        return {
            comm_consts.KEY_REPLYTYPE: (
                comm_consts.KEY_REPLYTYPE_NPCTALK
            )
        }

    @utils.time_it
    def end_conversation(
        self, input_json: dict[str, Any]
    ) -> dict[str, Any]:
        self._stop_undo_monitor()
        self._stop_review_monitor()
        self._stop_controls_monitor()

        if self.__talk:
            self.__talk.end()
            self.__talk = None

        logging.log(
            24,
            "\nConversations not starting when you select an NPC? "
            "See here:",
        )
        logging.log(
            25,
            "https://art-from-the-machine.github.io/Mantella/"
            "pages/issues_qna",
        )
        logging.log(
            24,
            "\nWaiting for player to select an NPC...",
        )

        return {
            comm_consts.KEY_REPLYTYPE: (
                comm_consts.KEY_REPLYTYPE_ENDCONVERSATION
            )
        }

    @utils.time_it
    def save_summary_only(self) -> bool:
        """Save summary/log without ending the active conversation."""
        if not self.__talk:
            return False

        self.__talk.save_summary_only()
        return True

    def process_stt_setup(
        self, input_json: dict[str, Any]
    ):
        """Process mic, text, or push-to-talk settings from the game."""
        if input_json[
            comm_consts.KEY_INPUTTYPE
        ] in (
            comm_consts.KEY_INPUTTYPE_MIC,
            comm_consts.KEY_INPUTTYPE_PTT,
        ):
            self.__mic_input = True

            if not self.__stt:
                self.__stt = Transcriber(
                    self.__config,
                    self.__stt_api_file,
                    self.__api_file,
                )

            if (
                input_json[comm_consts.KEY_INPUTTYPE]
                == comm_consts.KEY_INPUTTYPE_PTT
            ):
                self.__mic_ptt = True
        else:
            self.__mic_input = False

            if self.__stt:
                self.__stt.stop_listening()
                self.__stt = None

    # ============================================================
    # JSON construction
    # ============================================================

    @utils.time_it
    def character_to_json(
        self, character_to_jsonfy: Character
    ) -> dict[str, Any]:
        return {
            comm_consts.KEY_ACTOR_BASEID: (
                character_to_jsonfy.base_id
            ),
            comm_consts.KEY_ACTOR_NAME: (
                character_to_jsonfy.name
            ),
        }

    @utils.time_it
    def sentence_to_json(
        self,
        sentence_to_prepare: Sentence,
        topicID: int,
    ) -> dict[str, Any]:
        return {
            comm_consts.KEY_ACTOR_SPEAKER: (
                sentence_to_prepare.speaker.name
            ),
            comm_consts.KEY_ACTOR_LINETOSPEAK: (
                self.__abbreviate_text(
                    sentence_to_prepare.text.strip()
                )
            ),
            comm_consts.KEY_ACTOR_ISNARRATION: (
                sentence_to_prepare.is_narration
            ),
            comm_consts.KEY_ACTOR_VOICEFILE: (
                sentence_to_prepare.voice_file
            ),
            comm_consts.KEY_ACTOR_DURATION: (
                sentence_to_prepare.voice_line_duration
            ),
            comm_consts.KEY_ACTOR_ACTIONS: (
                sentence_to_prepare.actions
            ),
            comm_consts.KEY_CONTINUECONVERSATION_TOPICINFOFILE: (
                topicID
            ),
        }

    def __abbreviate_text(
        self, text_to_abbreviate: str
    ) -> str:
        return self.__game.modify_sentence_text_for_game(
            text_to_abbreviate
        )

    # ============================================================
    # Utilities
    # ============================================================

    @utils.time_it
    def __update_context(
        self, json: dict[str, Any]
    ):
        if self.__talk:
            if json.__contains__(comm_consts.KEY_ACTORS):
                actors_in_json: list[Character] = []

                for actor_json in json[
                    comm_consts.KEY_ACTORS
                ]:
                    if (
                        comm_consts.KEY_ACTOR_BASEID
                        in actor_json
                    ):
                        actor: Character | None = (
                            self.load_character(actor_json)
                        )
                        if actor:
                            actors_in_json.append(actor)

                self.__talk.add_or_update_character(
                    actors_in_json
                )

            location = None
            time_value = None
            ingame_events = None
            weather = ""
            custom_context_values: dict[str, Any] = {}

            if json.__contains__(comm_consts.KEY_CONTEXT):
                context_json = json[
                    comm_consts.KEY_CONTEXT
                ]

                if context_json.__contains__(
                    comm_consts.KEY_CONTEXT_LOCATION
                ):
                    location = context_json.get(
                        comm_consts.KEY_CONTEXT_LOCATION,
                        None,
                    )

                if context_json.__contains__(
                    comm_consts.KEY_CONTEXT_TIME
                ):
                    time_value = context_json[
                        comm_consts.KEY_CONTEXT_TIME
                    ]

                if context_json.__contains__(
                    comm_consts.KEY_CONTEXT_INGAMEEVENTS
                ):
                    ingame_events = context_json[
                        comm_consts.KEY_CONTEXT_INGAMEEVENTS
                    ]

                if context_json.__contains__(
                    comm_consts.KEY_CONTEXT_WEATHER
                ):
                    weather = (
                        self.__game.get_weather_description(
                            context_json[
                                comm_consts.KEY_CONTEXT_WEATHER
                            ]
                        )
                    )

                if context_json.__contains__(
                    comm_consts.KEY_CONTEXT_CUSTOMVALUES
                ):
                    custom_context_values = context_json[
                        comm_consts.KEY_CONTEXT_CUSTOMVALUES
                    ]

            self.__talk.update_context(
                location,
                time_value,
                ingame_events,
                weather,
                custom_context_values,
            )

    @utils.time_it
    def load_character(
        self, json: dict[str, Any]
    ) -> Character | None:
        try:
            base_id: str = (
                utils.convert_to_skyrim_hex_format(
                    str(json[comm_consts.KEY_ACTOR_BASEID])
                )
            )
            ref_id: str = (
                utils.convert_to_skyrim_hex_format(
                    str(json[comm_consts.KEY_ACTOR_REFID])
                )
            )

            if ref_id.startswith("FE"):
                ref_id = ref_id[-3:].rjust(6, "0")
            else:
                ref_id = ref_id[-6:]

            if base_id.startswith("FE"):
                base_id = base_id[-3:].rjust(6, "0")
            else:
                base_id = base_id[-6:]

            character_name: str = str(
                json[comm_consts.KEY_ACTOR_NAME]
            )
            gender: int = int(
                json[comm_consts.KEY_ACTOR_GENDER]
            )
            race: str = str(
                json[comm_consts.KEY_ACTOR_RACE]
            )
            actor_voice_model: str = str(
                json[comm_consts.KEY_ACTOR_VOICETYPE]
            )
            ingame_voice_model: str = (
                actor_voice_model.split("<")[1]
                .split(" ")[0]
            )
            is_in_combat: bool = bool(
                json[comm_consts.KEY_ACTOR_ISINCOMBAT]
            )
            is_enemy: bool = bool(
                json[comm_consts.KEY_ACTOR_ISENEMY]
            )
            relationship_rank: int = int(
                json[comm_consts.KEY_ACTOR_RELATIONSHIPRANK]
            )

            custom_values: dict[str, Any] = {}

            if json.__contains__(
                comm_consts.KEY_ACTOR_CUSTOMVALUES
            ):
                custom_values = json[
                    comm_consts.KEY_ACTOR_CUSTOMVALUES
                ]
                if not custom_values:
                    custom_values = {}

            equipment = Equipment({})

            if json.__contains__(
                comm_consts.KEY_ACTOR_EQUIPMENT
            ):
                equipment = Equipment(
                    self.__convert_to_equipment_item_dictionary(
                        json[
                            comm_consts.KEY_ACTOR_EQUIPMENT
                        ]
                    )
                )

            is_generic_npc: bool = False
            bio: str = ""
            tts_voice_model: str = ""
            csv_in_game_voice_model: str = ""
            advanced_voice_model: str = ""
            voice_accent: str = ""
            tts_service: str = ""
            llm_service: str = ""
            llm_model: str = ""

            is_player_character: bool = bool(
                json[comm_consts.KEY_ACTOR_ISPLAYER]
            )

            if (
                self.__talk
                and self.__talk.contains_character(ref_id)
            ):
                already_loaded_character = (
                    self.__talk.get_character(ref_id)
                )

                if already_loaded_character:
                    bio = already_loaded_character.bio
                    tts_voice_model = (
                        already_loaded_character.tts_voice_model
                    )
                    csv_in_game_voice_model = (
                        already_loaded_character
                        .csv_in_game_voice_model
                    )
                    advanced_voice_model = (
                        already_loaded_character
                        .advanced_voice_model
                    )
                    voice_accent = (
                        already_loaded_character.voice_accent
                    )
                    tts_service = getattr(
                        already_loaded_character,
                        "tts_service",
                        "",
                    )
                    llm_service = (
                        already_loaded_character.llm_service
                    )
                    llm_model = (
                        already_loaded_character.llm_model
                    )
                    is_generic_npc = (
                        already_loaded_character.is_generic_npc
                    )

            elif self.__talk and not is_player_character:
                external_info: external_character_info = (
                    self.__game.load_external_character_info(
                        base_id,
                        character_name,
                        race,
                        gender,
                        actor_voice_model,
                    )
                )

                bio = external_info.bio
                tts_voice_model = (
                    external_info.tts_voice_model
                )
                csv_in_game_voice_model = (
                    external_info.csv_in_game_voice_model
                )
                advanced_voice_model = (
                    external_info.advanced_voice_model
                )
                voice_accent = external_info.voice_accent
                tts_service = getattr(
                    external_info, "tts_service", ""
                )
                llm_service = external_info.llm_service
                llm_model = external_info.llm_model
                is_generic_npc = (
                    external_info.is_generic_npc
                )

                if is_generic_npc:
                    character_name = external_info.name
                    ingame_voice_model = (
                        external_info.ingame_voice_model
                    )

            elif (
                self.__talk
                and is_player_character
                and self.__config.voice_player_input
            ):
                if custom_values.__contains__(
                    comm_consts.KEY_ACTOR_PC_VOICEMODEL
                ):
                    tts_voice_model = (
                        self.__get_player_voice_model(
                            str(
                                custom_values[
                                    comm_consts
                                    .KEY_ACTOR_PC_VOICEMODEL
                                ]
                            )
                        )
                    )
                else:
                    tts_voice_model = (
                        self.__get_player_voice_model(None)
                    )

            return Character(
                base_id,
                ref_id,
                character_name,
                gender,
                race,
                is_player_character,
                bio,
                is_in_combat,
                is_enemy,
                relationship_rank,
                is_generic_npc,
                ingame_voice_model,
                tts_voice_model,
                csv_in_game_voice_model,
                advanced_voice_model,
                voice_accent,
                equipment,
                custom_values,
                tts_service,
                llm_service,
                llm_model,
            )
        except CharacterDoesNotExist:
            logging.log(23, "Restarting...")
            return None

    def error_message(
        self, message: str
    ) -> dict[str, Any]:
        return {
            comm_consts.KEY_REPLYTYPE: "error",
            "mantella_message": message,
        }

    @utils.time_it
    def __get_player_voice_model(
        self, game_value: str | None
    ) -> str:
        if game_value is None:
            return self.__config.player_voice_model
        return game_value

    @utils.time_it
    def __convert_to_equipment_item_dictionary(
        self, input_dict: dict[str, Any]
    ) -> dict[str, EquipmentItem]:
        result: dict[str, EquipmentItem] = {}

        if input_dict:
            for slot, item_name in input_dict.items():
                result[slot] = EquipmentItem(item_name)

        return result

    @utils.time_it
    def __try_preload_voice_model(self):
        """Preload the single NPC voice model when appropriate."""
        is_npc_speaking_first: bool = (
            self.__automatic_greeting
        )

        if (
            not self.__talk.context.npcs_in_conversation
            .contains_multiple_npcs()
            and is_npc_speaking_first
            and not self.__conv_has_narrator
        ):
            character_to_talk = (
                self.__talk.context.npcs_in_conversation
                .last_added_character
            )

            if character_to_talk:
                self.__talk.output_manager.tts.change_voice(
                    character_to_talk.tts_voice_model,
                    character_to_talk.in_game_voice_model,
                    character_to_talk.csv_in_game_voice_model,
                    character_to_talk.advanced_voice_model,
                    character_to_talk.voice_accent,
                    voice_gender=character_to_talk.gender,
                    voice_race=character_to_talk.race,
                )
            else:
                return self.error_message(
                    "Could not load initial character to talk to. "
                    "Please try again."
                )

    @utils.time_it
    def reload_character_data(self) -> bool:
        """Reload character CSV files and overrides from disk."""
        try:
            if self.__talk:
                logging.info(
                    "Ending active conversation for character "
                    "data reload..."
                )
                self.__talk.end()
                self.__talk = None
                logging.info("Active conversation ended.")

            logging.info(
                "Reloading character data from disk..."
            )

            if (
                self.__config.game.base_game
                == GameEnum.FALLOUT4
            ):
                self.__game = Fallout4(self.__config)
            else:
                self.__game = Skyrim(self.__config)

            self.__rememberer = Summaries(
                self.__game,
                self.__config,
                self.__client,
                self.__language_info["language"],
                None,
            )

            logging.info(
                "Character data reload completed successfully."
            )
            return True
        except Exception as e:
            logging.error(
                f"Error during character data reload: {e}"
            )
            return False
from typing import Any, Callable
from src.conversation.action import Action
from src.config.config_values import ConfigValues
from src.config.types.config_value_bool import ConfigValueBool
from src.config.types.config_value import ConfigValue
from src.config.types.config_value_group import ConfigValueGroup
from src.config.definitions.game_definitions import GameDefinitions
from src.config.definitions.language_definitions import LanguageDefinitions
from src.config.definitions.llm_definitions import LLMDefinitions
from src.config.types.config_value_path import ConfigValuePath
from src.config.types.config_value_string import ConfigValueString
from src.config.definitions.other_definitions import OtherDefinitions
from src.config.definitions.startup_definitions import StartupDefinitions
from src.config.definitions.prompt_definitions import PromptDefinitions
from src.config.definitions.stt_definitions import STTDefinitions
from src.config.definitions.tts_definitions import TTSDefinitions
from src.config.definitions.vision_definitions import VisionDefinitions
from src.config.definitions.model_profile_definitions import (
    ModelProfileDefinitions,
)
import sys


class MantellaConfigValueDefinitionsNew:
    @staticmethod
    def get_config_values(
        is_integrated: bool,
        actions: list[Action],
        on_value_change_callback: Callable[..., Any] | None = None,
    ) -> ConfigValues:
        result: ConfigValues = ConfigValues()
        is_integrated = "--integrated" in sys.argv

        game_category = ConfigValueGroup(
            "Game",
            "Game",
            "Settings for the games Mantella supports.",
            on_value_change_callback,
            is_integrated,
        )
        game_category.add_config_value(
            GameDefinitions.get_game_config_value()
        )
        game_category.add_config_value(
            GameDefinitions.get_skyrim_mod_folder_config_value()
        )
        game_category.add_config_value(
            GameDefinitions.get_skyrimvr_mod_folder_config_value()
        )
        game_category.add_config_value(
            GameDefinitions.get_fallout4_mod_folder_config_value()
        )
        game_category.add_config_value(
            GameDefinitions.get_fallout4vr_mod_folder_config_value()
        )
        game_category.add_config_value(
            GameDefinitions.get_fallout4_folder_config_value()
        )
        game_category.add_config_value(
            GameDefinitions.get_fallout4vr_folder_config_value()
        )
        result.add_base_group(game_category)

        # Hidden settings are persisted in config.ini but are not included
        # in the automatically generated Settings tabs.
        hidden_category = ConfigValueGroup(
            "Hidden",
            "Hidden",
            "Hidden settings",
            on_value_change_callback,
            is_hidden=True,
        )

        hidden_category.add_config_value(
            ConfigValueString(
                "bio_override_csv_path",
                "Bio Override CSV (optional)",
                "Optional: Path to the CSV override file to append "
                "base-only NPC bios to. You can enter a full CSV file "
                "path, or a directory (the file "
                "'character_overrides.csv' will be used). Leave empty "
                "to use the default personal override file.",
                "",
                [],
            )
        )

        # Bio Editor LLM settings.
        from src.config.types.config_value_selection import (
            ConfigValueSelection,
        )
        from src.config.types.config_value_int import ConfigValueInt
        from src.config.types.config_value_float import (
            ConfigValueFloat,
        )

        hidden_category.add_config_value(
            ConfigValueSelection(
                "bio_llm_api",
                "Bio LLM Service",
                "Service used by Bio Editor LLM requests.",
                "OpenRouter",
                [
                    "OpenRouter",
                    "OpenAI",
                    "NanoGPT",
                    "Hapuppy",
                    "CrofAI",
                    "KoboldCpp",
                    "textgenwebui",
                ],
                allows_free_edit=True,
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "bio_llm_model",
                "Bio LLM Model",
                "Model used by Bio Editor LLM requests.",
                "google/gemma-2-9b-it:free",
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueBool(
                "bio_llm_apply_profile",
                "Apply Bio LLM Profile",
                "Whether to apply model profile for Bio Editor "
                "requests.",
                False,
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueFloat(
                "bio_llm_temperature_override",
                "Bio LLM Temperature Override",
                "If > -1, overrides temperature for Bio Editor LLM "
                "requests.",
                -1.0,
                -1.0,
                2.0,
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueInt(
                "bio_llm_max_tokens_override",
                "Bio LLM Max Tokens Override",
                "If > 0, overrides max_tokens for Bio Editor LLM "
                "requests.",
                -1,
                -1,
                9999999,
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "bio_prompt_profiles",
                "Bio Prompt Profiles",
                "JSON object mapping prompt names to prompt text "
                "for Bio Editor.",
                "{}",
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "bio_prompt_selected",
                "Bio Prompt Selected",
                "Currently selected Bio Editor prompt name.",
                "",
                [],
            )
        )

        # Response Review — configured through the Response Review tab.
        hidden_category.add_config_value(
            ConfigValueBool(
                "response_review_enabled",
                "Response Review Enabled",
                "Hold NPC responses for manual confirmation before "
                "sending them to TTS.",
                False,
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "response_review_confirm_key",
                "Review Confirm Key",
                "Hotkey to confirm a held response and send it to TTS.",
                "y",
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "response_review_regen_key",
                "Review Regenerate Key",
                "Hotkey to delete a held response and regenerate it.",
                "u",
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "response_review_back_key",
                "Review Player-Turn Key",
                "Hotkey to delete a held response and return to the "
                "player's turn.",
                "o",
                [],
            )
        )

        # Conversation Controls — configured through its dedicated WebUI tab.
        hidden_category.add_config_value(
            ConfigValueBool(
                "interrupt_hotkey_enabled",
                "Interrupt Hotkey Enabled",
                "Allow a hotkey to stop generation and return to the "
                "player after the currently playing line.",
                True,
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "interrupt_hotkey",
                "Interrupt Hotkey",
                "Hotkey used to interrupt NPC generation/playback.",
                "x",
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueBool(
                "manual_playback_enabled",
                "Manual Playback Enabled",
                "Only play the next NPC line when the next-line "
                "hotkey is pressed.",
                False,
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "manual_next_line_key",
                "Manual Next-Line Hotkey",
                "Hotkey used to play the next line in manual "
                "playback mode.",
                "n",
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueString(
                "manual_previous_line_key",
                "Manual Previous-Line Hotkey",
                "Hotkey used to rewind and replay the previous line.",
                "b",
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueBool(
                "drop_last_sentences_enabled",
                "Drop Last Sentences Enabled",
                "Drop trailing spoken sentences before TTS and "
                "before saving history.",
                False,
                [],
            )
        )
        hidden_category.add_config_value(
            ConfigValueInt(
                "drop_last_sentences_count",
                "Drop Last Sentences Count",
                "Number of trailing spoken sentences to drop. "
                "Zero also disables dropping.",
                1,
                0,
                999,
                [],
            )
        )

        result.add_base_group(hidden_category)

        llm_category = ConfigValueGroup(
            "LLM",
            "Large Language Model",
            "Settings for the LLM providers and the LLMs themselves.",
            on_value_change_callback,
        )
        llm_category.add_config_value(
            LLMDefinitions.get_llm_api_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_model_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_multi_npc_llm_api_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_multi_npc_model_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_summary_llm_api_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_summary_model_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions
            .get_max_response_sentences_single_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions
            .get_max_response_sentences_multi_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_llm_params_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_multi_npc_llm_params_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_summary_llm_params_config_value()
        )
        llm_category.add_config_value(
            OtherDefinitions
            .get_conversation_summary_enabled_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions
            .get_multi_conversation_director_mode_config_value()
        )

        # Random LLM Selection.
        llm_category.add_config_value(
            OtherDefinitions
            .get_random_llm_one_on_one_per_request_enabled_config_value()
        )
        llm_category.add_config_value(
            OtherDefinitions
            .get_random_llm_multi_npc_per_request_enabled_config_value()
        )
        llm_category.add_config_value(
            OtherDefinitions.get_llm_pool_one_on_one_config_value()
        )
        llm_category.add_config_value(
            OtherDefinitions.get_llm_pool_multi_npc_config_value()
        )

        # Multi-NPC LLM Configuration.
        llm_category.add_config_value(
            LLMDefinitions.get_sonnet_prompt_caching_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_multi_npc_bios_only_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions
            .get_allow_per_character_llm_overrides_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions
            .get_enable_character_tag_reading_config_value()
        )
        llm_category.add_config_value(
            OtherDefinitions
            .get_random_llm_one_on_one_enabled_config_value()
        )
        llm_category.add_config_value(
            OtherDefinitions
            .get_random_llm_multi_npc_enabled_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_wait_time_buffer_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_custom_token_count_config_value()
        )
        llm_category.add_config_value(
            LLMDefinitions
            .get_multi_npc_custom_token_count_config_value()
        )

        # Summary LLM Configuration.
        llm_category.add_config_value(
            LLMDefinitions
            .get_summary_custom_token_count_config_value()
        )

        llm_category.add_config_value(
            LLMDefinitions.get_narration_handling()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_narrator_voice()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_narration_start_indicators()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_narration_end_indicators()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_speech_start_indicators()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_speech_end_indicators()
        )
        llm_category.add_config_value(
            LLMDefinitions.get_narration_indicators()
        )
        result.add_base_group(llm_category)

        tts_category = ConfigValueGroup(
            "TTS",
            "Text-to-Speech",
            "Settings for the TTS methods Mantella supports.",
            on_value_change_callback,
        )
        tts_category.add_config_value(
            TTSDefinitions.get_tts_service_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xvasynth_folder_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_folder_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_piper_folder_config_value(
                is_integrated
            )
        )
        tts_category.add_config_value(
            TTSDefinitions.get_lipgen_folder_config_value(
                is_integrated
            )
        )
        tts_category.add_config_value(
            TTSDefinitions.get_facefx_folder_config_value(
                is_integrated
            )
        )
        tts_category.add_config_value(
            TTSDefinitions.get_number_words_tts_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_lip_generation_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_fast_response_mode_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions
            .get_fast_response_mode_volume_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_url_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_default_model_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_device_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_deepspeed_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_lowvram_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_data_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_xtts_accent_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_url_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_server_folder_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_model_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_backend_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_voices_folder_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_tag_mode_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions
            .get_higgs_use_default_params_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_temperature_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_top_p_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_top_k_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_max_tokens_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_text_chunk_size_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_seed_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_data_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_sample_rate_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_max_retries_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_higgs_cache_enabled_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_tts_print_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_tts_process_device_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_pace_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_use_cleanup_config_value()
        )
        tts_category.add_config_value(
            TTSDefinitions.get_use_sr_config_value()
        )
        result.add_base_group(tts_category)

        stt_category = ConfigValueGroup(
            "STT",
            "Speech-to-Text",
            "Settings for the STT methods Mantella supports.",
            on_value_change_callback,
        )
        stt_category.add_config_value(
            STTDefinitions.get_audio_threshold_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_allow_interruption_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_ptt_enabled_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_ptt_hotkey_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_save_mic_input_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_stt_service_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_pause_threshold_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_play_cough_sound_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_listen_timeout_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_moonshine_model_size_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_whisper_model_size_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_proactive_mic_mode_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_min_refresh_secs_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions
            .get_external_whisper_service_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_whisper_url_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_stt_language_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_stt_translate_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_process_device_config_value()
        )
        stt_category.add_config_value(
            STTDefinitions.get_moonshine_folder_config_value(
                is_integrated
            )
        )
        result.add_base_group(stt_category)

        vision_category = ConfigValueGroup(
            "Vision",
            "Vision",
            "Vision settings.",
            on_value_change_callback,
        )
        vision_category.add_config_value(
            VisionDefinitions.get_vision_enabled_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_low_resolution_mode_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_save_screenshot_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_image_quality_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_resize_method_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_capture_offset_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_custom_vision_model_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_vision_llm_api_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_vision_model_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions
            .get_vision_custom_token_count_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_vision_llm_params_config_value()
        )
        vision_category.add_config_value(
            VisionDefinitions.get_use_game_screenshots_config_value()
        )
        result.add_base_group(vision_category)

        language_category = ConfigValueGroup(
            "Language",
            "Language",
            "Change the language used by Mantella as well as keywords.",
            on_value_change_callback,
        )
        language_category.add_config_value(
            LanguageDefinitions.get_language_config_value()
        )
        language_category.add_config_value(
            LanguageDefinitions
            .get_end_conversation_keyword_config_value()
        )
        language_category.add_config_value(
            LanguageDefinitions.get_goodbye_npc_response()
        )
        language_category.add_config_value(
            LanguageDefinitions
            .get_collecting_thoughts_npc_response()
        )

        for action in actions:
            language_category.add_config_value(
                LanguageDefinitions.get_action_keyword_override(
                    action
                )
            )

        result.add_base_group(language_category)

        prompts_category = ConfigValueGroup(
            "Prompts",
            "Prompts",
            "Change the basic prompts used by Mantella.",
            on_value_change_callback,
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_skyrim_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions
            .get_skyrim_multi_npc_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions
            .get_skyrim_multi_npc_director_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_skyrim_radiant_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_fallout4_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions
            .get_fallout4_multi_npc_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions
            .get_fallout4_radiant_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_memory_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_resummarize_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_vision_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_radiant_start_prompt_config_value()
        )
        prompts_category.add_config_value(
            PromptDefinitions.get_radiant_end_prompt_config_value()
        )
        result.add_base_group(prompts_category)

        startup_category = ConfigValueGroup(
            "Startup",
            "Startup",
            "Startup settings.",
            on_value_change_callback,
        )
        startup_category.add_config_value(
            StartupDefinitions.get_auto_launch_ui_config_value()
        )
        startup_category.add_config_value(
            StartupDefinitions.get_play_startup_sound_config_value()
        )
        startup_category.add_config_value(
            StartupDefinitions.get_remove_mei_folders_config_value()
        )
        result.add_base_group(startup_category)

        other_category = ConfigValueGroup(
            "Other",
            "Other",
            "Other settings.",
            on_value_change_callback,
        )
        other_category.add_config_value(
            OtherDefinitions.get_automatic_greeting_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_active_actions(actions)
        )
        other_category.add_config_value(
            OtherDefinitions
            .get_reload_character_data_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_save_summary_now_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_max_count_events_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_events_refresh_time_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_hourly_time_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_player_character_description()
        )
        other_category.add_config_value(
            OtherDefinitions.get_voice_player_input()
        )
        other_category.add_config_value(
            OtherDefinitions.get_player_voice_model()
        )
        other_category.add_config_value(
            OtherDefinitions
            .get_save_audio_data_to_character_folder_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_hot_swap_enabled_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_port_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions
            .get_show_http_debug_messages_config_value()
        )
        other_category.add_config_value(
            OtherDefinitions.get_advanced_logs_config_value()
        )
        result.add_base_group(other_category)

        model_profiles_category = ConfigValueGroup(
            "Model Profiles",
            "Model Profiles",
            "Model profiles allow you to create parameter profiles "
            "for each model. These profiles can be applied across "
            "the entire system when profile application is enabled, "
            "making it convenient for users who want to assign "
            "different providers, temperatures, enable/disable "
            "thinking modes, and other parameters for different "
            "models.",
            on_value_change_callback,
        )
        model_profiles_category.add_config_value(
            ModelProfileDefinitions
            .get_selected_service_config_value()
        )
        model_profiles_category.add_config_value(
            ModelProfileDefinitions.get_selected_model_config_value()
        )
        model_profiles_category.add_config_value(
            ModelProfileDefinitions
            .get_profile_parameters_config_value()
        )
        model_profiles_category.add_config_value(
            LLMDefinitions
            .get_apply_profile_one_on_one_config_value()
        )
        model_profiles_category.add_config_value(
            LLMDefinitions
            .get_apply_profile_multi_npc_config_value()
        )
        model_profiles_category.add_config_value(
            LLMDefinitions
            .get_apply_profile_summaries_config_value()
        )
        model_profiles_category.add_config_value(
            ModelProfileDefinitions
            .get_example_profile_json_config_value()
        )
        result.add_base_group(model_profiles_category)

        return result
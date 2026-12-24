import os
from enum import Enum, auto
from src.config.types.config_value import ConfigValue, ConfigValueTag
from src.config.types.config_value_bool import ConfigValueBool
from src.config.types.config_value_float import ConfigValueFloat
from src.config.types.config_value_int import ConfigValueInt
from src.config.types.config_value_path import ConfigValuePath
from src.config.types.config_value_selection import ConfigValueSelection
from src.config.types.config_value_string import ConfigValueString
from src.config.config_value_constraint import ConfigValueConstraint, ConfigValueConstraintResult

class TTSEnum(Enum):
    PIPER = auto()
    XTTS = auto()
    XVASYNTH = auto()
    HIGGS = auto()

    @property
    def display_name(self) -> str:
        return {
            self.PIPER: 'Piper',
            self.XTTS: 'XTTS',
            self.XVASYNTH: 'xVASynth',
            self.HIGGS: 'Higgs (audio.cpp)',
        }[self]

class TTSDefinitions:
    class ResourceFolderExistsChecker(ConfigValueConstraint[str]):
        def __init__(self) -> None:
            super().__init__(f"Selected folder must contain subfolder '\\resources\\'!")

        def apply_constraint(self, value_to_apply_to: str) -> ConfigValueConstraintResult:
            if not os.path.exists(f"{value_to_apply_to}\\resources\\"):
                return ConfigValueConstraintResult(f'''
The selected folder for xVASynth is missing the expected subfolder '\\resources\\'. 
If you have trouble installing the xVASynth version from Nexus, try installing it from Steam.''')
            else:
                return ConfigValueConstraintResult()
        
    @staticmethod
    def get_tts_service_config_value() -> ConfigValue:
        description = """The TTS service used by Mantella as default.

Support TTS service selection for each character. (for example, Xvasynth for Serana and Piper for the rest). Need to add a new column "tts_service" in the main/override CSV file. When leaving empty, use the default option (whichever is selected in the UI)

Example values in the 'tts_service' column: 'piper', 'xtts', 'xvasynth', 'xva' (both can refer to the Xvasynth), or 'higgs'"""
        options = [e.display_name for e in TTSEnum]
        return ConfigValueSelection("tts_service", "TTS Service", description, TTSEnum.PIPER.display_name, options, list(TTSEnum))

    @staticmethod
    def get_xvasynth_folder_config_value() -> ConfigValue:
        return ConfigValuePath("xvasynth_folder", "xVASynth Folder", "The folder you have xVASynth downloaded to (the folder that contains xVASynth.exe).", "C:\\Games\\Steam\\steamapps\\common\\xVASynth","xVASynth.exe",[TTSDefinitions.ResourceFolderExistsChecker()])
    
    @staticmethod
    def get_xtts_folder_config_value() -> ConfigValue:
        return ConfigValuePath("xtts_server_folder", "XTTS Folder", "The folder you have the XTTS server downloaded to (the folder that contains xtts-api-server-mantella.exe).", "C:\\Games\\Steam\\steamapps\\common\\XTTS","xtts-api-server-mantella.exe")
    
    @staticmethod
    def get_piper_folder_config_value(is_hidden: bool = False) -> ConfigValue:
        #Note(Leidtier): Because this is a Frankenparameter, I just set it to be a string. It SHOULD be a path, but this would require a different handling of the default empty state
        return ConfigValueString("piper_folder", "Piper Folder", "The folder where Piper is installed (where piper.exe exists).", "", is_hidden=is_hidden)

    @staticmethod
    def get_lipgen_folder_config_value(is_hidden: bool = False) -> ConfigValue:
        #Note(Leidtier): Because this is a Frankenparameter, I just set it to be a string. It SHOULD be a path, but this would require a different handling of the default empty state
        description = """The LipGenerator program is required by Bethesda games to accurately lip sync voicelines.
                        Please install the Creation Kit from Steam. Once installed, set this path to be the same path as your game folder (where the exectuable is located)."""
        return ConfigValueString("lipgen_folder", "LipGenerator Folder", description, "", is_hidden=is_hidden)
    
    @staticmethod
    def get_facefx_folder_config_value(is_hidden: bool = False) -> ConfigValue:
        #Note(Leidtier): Because this is a Frankenparameter, I just set it to be a string. It SHOULD be a path, but this would require a different handling of the default empty state
        facefx_discription = """The FaceFXWrapper is an alternative program to LipGenerator. Lip sync generation is required by Bethesda games to accurately lip sync voicelines.
                                This path does not need to be set if you have the LipGenerator folder configured."""
        return ConfigValueString("facefx_folder", "FaceFXWrapper Folder", facefx_discription, "", is_hidden=is_hidden)
    
    @staticmethod
    def get_number_words_tts_config_value() -> ConfigValue:
        description = """Minimum threshold of words in a sentence needed before sending to the TTS service.
                        TTS services often struggle with synthesizing short voicelines, so increasing this threshold can improve quality."""
        return ConfigValueInt("number_words_tts","Number of Words TTS",description, 3, 1, 999999)
    
    @staticmethod
    def get_lip_generation_config_value() -> ConfigValue:
        description = """Whether to generate lip sync files for spoken voicelines. Disable this setting to improve response times.
                        Set to 'Lazy' to skip lip syncing only for the first sentence spoken of every response."""
        return ConfigValueSelection("lip_generation","Lip File Generation",description,"Enabled",["Enabled","Lazy","Disabled"],tags=[ConfigValueTag.advanced])
    
    @staticmethod
    def get_fast_response_mode_config_value() -> ConfigValue:
        description = """Whether to play the first voiceline of every response directly from the Mantella exe instead of in-game (Skyrim only).
                        Enable this setting to improve response times.
                        Disable this setting to play all voicelines natively in-game."""
        return ConfigValueBool("fast_response_mode","Fast Response Mode", description, False, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    @staticmethod
    def get_fast_response_mode_volume_config_value() -> ConfigValue:
        description = """Adjust the volume of the first delivered voiceline (from 1-100) if Fast Response Mode is enabled."""
        return ConfigValueInt("fast_response_mode_volume","Fast Response Mode Volume", description, 40, 1, 100, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    # XTTS Section

    @staticmethod
    def get_xtts_url_config_value() -> ConfigValue:
        description = """The URL that your XTTS server is running on.
                        Examples:
                        http://127.0.0.1:8020 when running XTTS locally.
                        https://{POD_ID}-8020.proxy.runpod.net when running XTTS in a RunPod GPU pod."""
        return ConfigValueString("xtts_url","XTTS URL",description, "http://127.0.0.1:8020",tags=[ConfigValueTag.advanced])
    
    @staticmethod
    def get_xtts_default_model_config_value() -> ConfigValue:
        return ConfigValueSelection("xtts_default_model","XTTS Default Model","Official base XTTS-V2 model to use.", "main",["v2.0.0", "v2.0.1", "v2.0.2", "v2.0.3", "main"],tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])

    @staticmethod
    def get_xtts_device_config_value() -> ConfigValue:
        return ConfigValueSelection("xtts_device","XTTS Device","Set to cpu or cuda (NVIDIA GPUs only). You can also specify which NVIDIA GPU to use (cuda:0, cuda:1 etc)", "cpu" ,["cpu", "cuda", "cuda:0", "cuda:1", "cuda:2","cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7"],tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])

    @staticmethod
    def get_xtts_deepspeed_config_value() -> ConfigValue:
        return ConfigValueBool("xtts_deepspeed","XTTS DeepSpeed","Allows you to speed up processing by several times (highly recommended for NVIDIA GPU players!).\nOnly usable with an NVIDIA GPU that supports CUDA 11.8+.", False, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])

    @staticmethod
    def get_xtts_lowvram_config_value() -> ConfigValue:
        description = """The mode in which the model will be stored in RAM and when the processing occurs it will move to VRAM. The difference in speed is small.
                    If you don't want to pre-generate the latents for every speaker, enable this setting or else it will generate the latents at every start."""
        return ConfigValueBool("xtts_lowvram","XTTS Low VRAM", description, True, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    @staticmethod
    def get_xtts_data_config_value() -> ConfigValue:
        value = """{"temperature": 0.75,
                    "length_penalty": 1.0,
                    "repetition_penalty": 5.0,
                    "top_k": 50,
                    "top_p": 0.85,
                    "speed": 1,
                    "enable_text_splitting": true,
                    "stream_chunk_size": 100}"""
        return ConfigValueString("xtts_data","XTTS Data","Default settings passed to the XTTS API server.", value,tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    @staticmethod
    def get_xtts_accent_config_value() -> ConfigValue:
        description = """Note that this setting is only available for Skyrim.
        Changes the 'accent' of NPCs by sending the language value from data/Skyrim/skyrim_characters.csv's lang_override column to XTTS.\nThis helps give NPC's unique-sounding voices, even when they use the same base voice model."""
        return ConfigValueBool("xtts_accent", "XTTS Accent", description, False, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    # Higgs (audio.cpp) Section

    @staticmethod
    def get_higgs_url_config_value() -> ConfigValue:
        description = """The URL the audiocpp_server is running on.
                        When using the audio.cpp WebUI, load the Higgs model there first - the WebUI spawns the server on port 8088."""
        return ConfigValueString("higgs_url", "Higgs Server URL", description, "http://127.0.0.1:8088", tags=[ConfigValueTag.advanced])

    @staticmethod
    def get_higgs_server_folder_config_value() -> ConfigValue:
        description = """The folder containing audiocpp_server.exe (e.g. C:\\Games\\Audiocppstuff\\audio.cpp\\build\\windows-cuda-release\\bin).
                        Only used for the auto-launch fallback when the server is not already running."""
        return ConfigValueString("higgs_server_folder", "Higgs (audio.cpp) Folder", description, "", tags=[ConfigValueTag.advanced])

    @staticmethod
    def get_higgs_model_config_value() -> ConfigValue:
        description = """Which Higgs GGUF to load when Mantella auto-launches the server.
                        bf16 = best quality (~10GB VRAM), q8_0 = faster/smaller (~6GB VRAM).
                        When the server is started via the audio.cpp WebUI, the model loaded there is used instead."""
        return ConfigValueSelection("higgs_model", "Higgs Model (Quant)", description,
            "q8_0", ["q8_0", "bf16"], allows_free_edit=True, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_backend_config_value() -> ConfigValue:
        return ConfigValueSelection("higgs_backend", "Higgs Backend", "Inference backend for the auto-launch fallback (cuda = NVIDIA GPU).",
            "cuda", ["cuda", "cpu"], tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_voices_folder_config_value() -> ConfigValue:
        description = """Folder containing Higgs voice folders. Each subfolder = one voice:
        female_nord\\sample.wav  (5-15s clean reference audio)
        female_nord\\sample.txt  (exact transcript; empty/missing = audio-only cloning)
        female_nord\\voice.json  (optional per-voice parameter overrides, e.g. {"temperature": 0.7})
        Relative paths resolve against the Mantella folder. Voice folder names must match the CVC voice name, lowercased with spaces removed (same rule as XTTS speaker folders)."""
        return ConfigValueString("higgs_voices_folder", "Higgs Voices Folder", description, "data\\higgs_voices")

    @staticmethod
    def get_higgs_tag_mode_config_value() -> ConfigValue:
        description = """How to handle Higgs style tags (<|emotion:...|>, <|prosody:...|>, <|sfx:...|>) in NPC dialogue.
        Off = tags are stripped everywhere (use this if your audio.cpp build doesn't speak them correctly).
        Clean History = tags go to Higgs TTS only; conversation history, subtitles and lip-sync stay clean.
        Persistent = tags also stay in conversation history, so future LLM responses can see prior emotional delivery."""
        return ConfigValueSelection("higgs_tag_mode", "Higgs Style Tags", description,
            "Clean History", ["Off", "Clean History", "Persistent"], tags=[ConfigValueTag.share_row])

    # Higgs generation parameters.
    # Merge order: server defaults < these UI fields < Higgs Extra Data (JSON) < per-voice voice.json (wins per key).

    @staticmethod
    def get_higgs_use_default_params_config_value() -> ConfigValue:
        return ConfigValueBool("higgs_use_default_params", "Higgs: Use Server Defaults",
            "If enabled, NO generation parameters are sent - the audio.cpp server's own built-in defaults are used for everything. "
            "When disabled, the Higgs fields below are sent with every request.",
            False, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_temperature_config_value() -> ConfigValue:
        return ConfigValueFloat("higgs_temperature", "Higgs Temperature",
            "Higgs sampling temperature (server default 0.8). Higher = more expressive but more prone to runaway generation.",
            0.8, 0.0, 2.0, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_top_p_config_value() -> ConfigValue:
        return ConfigValueFloat("higgs_top_p", "Higgs Top P",
            "Nucleus sampling threshold (server default 0.8).",
            0.8, 0.0, 1.0, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_top_k_config_value() -> ConfigValue:
        return ConfigValueInt("higgs_top_k", "Higgs Top K",
            "Top-K sampling pool size (server default 30). 0 disables top-k filtering.",
            30, 0, 200, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_max_tokens_config_value() -> ConfigValue:
        return ConfigValueInt("higgs_max_tokens", "Higgs Max Tokens",
            "Audio token budget per request (server default 2048). If a line hits this before finishing, the server returns "
            "'reached max_tokens before EOC' - Mantella then retries with a new seed and double this budget.",
            2048, 256, 8192, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_text_chunk_size_config_value() -> ConfigValue:
        return ConfigValueInt("higgs_text_chunk_size", "Higgs Text Chunk Size",
            "Server-side chunking of long input text (server default 1024).",
            1024, 100, 4096, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_seed_config_value() -> ConfigValue:
        return ConfigValueInt("higgs_seed", "Higgs Seed",
            "-1 = a random seed is rolled per request (the server rejects negative seeds, so this is done client-side, exactly like "
            "the audio.cpp WebUI). A fixed seed (e.g. 1234, the WebUI default) makes output reproducible. "
            "Note: retries always re-roll the seed, since a failed seed + same input fails the same way.",
            -1, -1, 2147483647, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_data_config_value() -> ConfigValue:
        return ConfigValueString("higgs_data", "Higgs Extra Data (JSON)",
            "Extra generation options as JSON. Keys here OVERRIDE the dedicated Higgs fields above; per-voice voice.json "
            "overrides both. Leave as {} normally. Confirmed Higgs options: temperature, top_p, top_k, max_tokens, text_chunk_size, seed.",
            "{}", tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_sample_rate_config_value() -> ConfigValue:
        return ConfigValueSelection("higgs_sample_rate", "Higgs Output Sample Rate",
            "Source = keep Higgs' native 24kHz output (bit-faithful, plays fine in-game - same as Mantella's XTTS path). "
            "44100 = upsample to 44.1kHz via scipy polyphase resampling.",
            "Source (unchanged)", ["Source (unchanged)", "44100 (upscaled)"],
            tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_max_retries_config_value() -> ConfigValue:
        return ConfigValueInt("higgs_max_retries", "Higgs Max Retries",
            "Retries per voiceline when the server returns an error (e.g. 'reached max_tokens before EOC'). "
            "Each retry uses a new random seed and double max_tokens. 0 = fail immediately.",
            2, 0, 5, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])

    @staticmethod
    def get_higgs_cache_enabled_config_value() -> ConfigValue:
        return ConfigValueBool("higgs_cache_enabled", "Higgs Audio Cache",
            "Cache generated WAVs (keyed by text+voice+settings) in a _cache subfolder of the voices folder. Repeated lines play instantly.",
            True, tags=[ConfigValueTag.advanced, ConfigValueTag.share_row])
    
    # xVASynth section
    @staticmethod
    def get_tts_process_device_config_value() -> ConfigValue:
        description = "Whether to run xVASynth server (unless already running) on your CPU or a NVIDIA GPU (with CUDA installed).\nThis setting has a minimal effect on response times."
        return ConfigValueSelection("tts_process_device","xVASynth Process Device", description, "cpu", ["cpu", "gpu"], tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])

    @staticmethod
    def get_pace_config_value() -> ConfigValue:
        description = """The default speed of talking. The effect can vary between voices.
                        0.5 = 2x faster; 2 = 2x slower"""
        return ConfigValueFloat("pace","xVASynth Pace", description, 1.0, 0.1, 2.0, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    @staticmethod
    def get_use_cleanup_config_value() -> ConfigValue:
        description = """Whether to try to reduce noise and the robot-sounding nature of xVASynth generated speech.
                        Has a slight impact on processing speed for the CPU.
                        Not meant to be used on voices that have post-effects attached to them (echoes, reverbs, etc)."""
        return ConfigValueBool("use_cleanup","xVASynth Cleanup",description, False, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    @staticmethod
    def get_use_sr_config_value() -> ConfigValue:
        description = """Whether to improve the quality of your audio through Super-resolution of 22050Hz audio into 48000Hz audio.
                        This is a fairly slow process on CPUs, but on some GPUs it can be relatively fast."""
        return ConfigValueBool("use_sr","xVASynth Super Resolution",description, False, tags=[ConfigValueTag.advanced,ConfigValueTag.share_row])
    
    @staticmethod
    def get_tts_print_config_value() -> ConfigValue:
        return ConfigValueBool("tts_print","Print TTS Output","Print the output from the TTS service in the Mantella.exe window.", False, tags=[ConfigValueTag.advanced])
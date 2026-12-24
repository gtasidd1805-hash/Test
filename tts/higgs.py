import os
import re
import json
import time
import random
import shutil
import hashlib
import logging
import requests
import soundfile as sf
import numpy as np
from subprocess import Popen
from src.config.config_loader import ConfigLoader
from src.tts.ttsable import TTSable
from src.tts.synthesization_options import SynthesizationOptions
from src import utils

# Matches every tag form the LLM emits:
# <|emotion:sadness|>, <|emotion: sadness|>, <style: whispering>, <prosody:pause>, <sfx:laughter>
HIGGS_TAG_RE = re.compile(r'<\|?\s*([a-zA-Z_]+)\s*:\s*([^<>|]+?)\s*\|?>')
HIGGS_PARTIAL_RE = re.compile(r'<\|?\s*[a-zA-Z_]*\s*:?\s*$')
HIGGS_ORPHAN_RE = re.compile(r'^\s*([^<>|]*?)\|?>')

STICKY_KINDS = ('emotion', 'style', 'prosody')
RESET_VALUES = {'neutral', 'normal', 'default', 'none', 'off'}

# The complete, documented Higgs option set in audio.cpp - nothing else is confirmed.
KNOWN_HIGGS_OPTIONS = {'temperature', 'top_k', 'top_p', 'max_tokens', 'text_chunk_size', 'seed'}

def _normalize_tag_value(v: str) -> str:
    return re.sub(r'\s+', '', v.strip().lower())

def strip_higgs_tags(text: str) -> str:
    return HIGGS_TAG_RE.sub('', text or '')

def normalize_higgs_tags(text: str) -> str:
    def _fix(m: re.Match) -> str:
        return f"<|{m.group(1).strip().lower()}:{_normalize_tag_value(m.group(2))}|>"
    return HIGGS_TAG_RE.sub(_fix, text or '')

def clean_higgs_fragments(text: str) -> str:
    text = re.sub(r'<\|?\s*[a-zA-Z_]+\s*:\s*$', '', text or '')
    text = re.sub(r'^\s*[a-zA-Z_]+\s*\|?>', '', text or '')
    return text.strip()

class HiggsDeliveryState:
    """Sticky emotion/style/prosody across per-sentence TTS requests (Higgs has no
    memory between requests). Repairs tags split by Mantella's sentence cutting."""

    def __init__(self):
        self.active: dict[str, str] = {}
        self.partial: str = ''

    def reset(self):
        self.active.clear()
        self.partial = ''

    def process(self, text: str) -> tuple[str, str]:
        if not text:
            return '', ''

        if self.partial:
            m = HIGGS_ORPHAN_RE.match(text)
            if m:
                candidate = self.partial + m.group(1) + '|>'
                tm = HIGGS_TAG_RE.fullmatch(candidate)
                if tm and tm.group(1).lower() in STICKY_KINDS:
                    kind = tm.group(1).lower()
                    value = _normalize_tag_value(tm.group(2))
                    if value in RESET_VALUES:
                        self.active.pop(kind, None)
                    else:
                        self.active[kind] = value
                text = text[m.end():]
            self.partial = ''

        text = text.lstrip()
        while True:
            m = HIGGS_TAG_RE.match(text)
            if not m or m.group(1).lower() not in STICKY_KINDS:
                break
            kind = m.group(1).lower()
            value = _normalize_tag_value(m.group(2))
            if value in RESET_VALUES:
                self.active.pop(kind, None)
            else:
                self.active[kind] = value
            text = text[m.end():].lstrip()

        prefix = ''.join(f'<|{k}:{self.active[k]}|>' for k in STICKY_KINDS if k in self.active)

        def _sub(m: re.Match) -> str:
            kind = m.group(1).lower()
            value = _normalize_tag_value(m.group(2))
            if kind in STICKY_KINDS:
                if value in RESET_VALUES:
                    self.active.pop(kind, None)
                    return ''
                self.active[kind] = value
            return f'<|{kind}:{value}|>'
        text = HIGGS_TAG_RE.sub(_sub, text)

        pm = HIGGS_PARTIAL_RE.search(text)
        if pm and '<' in pm.group(0):
            self.partial = pm.group(0).strip()
            text = text[:pm.start()]

        clean = strip_higgs_tags(text).strip()
        tts = (prefix + text).strip()
        return tts, clean

class Higgs(TTSable):
    """Higgs Audio v3 via audiocpp_server (/v1/audio/speech, top-level params)."""

    MODEL_FILES = {
        "q8_0": "models/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf",
        "bf16": "models/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-bf16.gguf",
    }

    @utils.time_it
    def __init__(self, config: ConfigLoader, game) -> None:
        super().__init__(config)
        self.__url = config.higgs_url.rstrip('/')
        self.__server_folder = config.higgs_server_folder
        self.__model_rel = self.MODEL_FILES.get(config.higgs_model, config.higgs_model)
        self.__backend = config.higgs_backend
        self.__voices_folder = config.higgs_voices_folder
        if not os.path.isabs(self.__voices_folder):
            self.__voices_folder = os.path.join(str(utils.resolve_path()), self.__voices_folder)
        self.__cache_folder = os.path.join(self.__voices_folder, "_cache")
        self.__cache_enabled = config.higgs_cache_enabled

        # --- generation parameters (getattr guards so a stale config_loader can't crash this) ---
        self.__use_default_params = getattr(config, 'higgs_use_default_params', False)
        self.__target_rate = 44100 if "44" in getattr(config, 'higgs_sample_rate', 'Source') else None
        self.__max_retries = max(0, int(getattr(config, 'higgs_max_retries', 2)))

        if self.__use_default_params:
            self.__params: dict = {}
            logging.log(self._loglevel, "Higgs: 'Use Server Defaults' enabled - no generation parameters will be sent")
        else:
            self.__params = {
                "temperature": getattr(config, 'higgs_temperature', 0.8),
                "top_p": getattr(config, 'higgs_top_p', 0.8),
                "top_k": getattr(config, 'higgs_top_k', 30),
                "max_tokens": getattr(config, 'higgs_max_tokens', 2048),
                "text_chunk_size": getattr(config, 'higgs_text_chunk_size', 1024),
                "seed": getattr(config, 'higgs_seed', -1),
            }
        # layer 3: extra catch-all JSON (only for keys NOT covered by the dedicated fields)
        try:
            extra = json.loads(config.higgs_data.replace('\n', '')) if config.higgs_data.strip() else {}
            if isinstance(extra, dict) and extra:
                self.__params.update(extra)
        except Exception:
            logging.error("higgs_data is not valid JSON, ignoring it")

        logging.log(self._loglevel, 'Connecting to audio.cpp server (Higgs)...')
        self._check_server_running()
        self.__model_id = self._discover_model_id()
        self.__voices = self._scan_voices()
        self.__voice_overrides: dict[str, dict] = {}
        self.__ref_texts: dict[str, str] = {}
        self.__current_voice: str | None = None
        logging.log(self._loglevel, f"Higgs generation params: {json.dumps(self.__params) or '(server defaults)'}")

    # ---------- voice management ----------

    def _scan_voices(self) -> dict[str, str]:
        voices = {}
        if os.path.isdir(self.__voices_folder):
            for entry in os.listdir(self.__voices_folder):
                folder = os.path.join(self.__voices_folder, entry)
                if os.path.isdir(folder) and not entry.startswith('_') and \
                   os.path.isfile(os.path.join(folder, "sample.wav")):
                    voices[self._sanitize_voice_name(entry)] = folder
        if not voices:
            logging.error(f"No Higgs voices found in '{self.__voices_folder}'. Expected e.g. female_nord\\sample.wav")
        return voices

    @utils.time_it
    def change_voice(self, voice: str, in_game_voice: str | None = None, csv_in_game_voice: str | None = None,
                     advanced_voice_model: str | None = None, voice_accent: str | None = None,
                     voice_gender: int | None = None, voice_race: str | None = None):
        logging.log(self._loglevel, 'Loading Higgs voice...')
        selected = None
        for voice_type in [advanced_voice_model, voice, in_game_voice, csv_in_game_voice]:
            if voice_type:
                cleaned = self._sanitize_voice_name(voice_type)
                if cleaned in self.__voices:
                    selected = cleaned
                    break
        if not selected:
            logging.error(f"Could not find Higgs voice folder for '{voice}' in {self.__voices_folder}")
            return

        self.__current_voice = selected
        self._last_voice = voice if isinstance(voice, str) else selected

        if selected not in self.__ref_texts:
            folder = self.__voices[selected]
            txt = os.path.join(folder, "sample.txt")
            self.__ref_texts[selected] = open(txt, encoding='utf-8').read().strip() if os.path.isfile(txt) else ""
            ovr = os.path.join(folder, "voice.json")
            try:
                overrides = json.load(open(ovr, encoding='utf-8')) if os.path.isfile(ovr) else {}
                if not isinstance(overrides, dict):
                    overrides = {}
                unknown = [k for k in overrides if k not in KNOWN_HIGGS_OPTIONS]
                if unknown:
                    logging.warning(f"Higgs voice '{selected}': voice.json has unrecognized options {unknown}. "
                                    f"Confirmed Higgs options: {sorted(KNOWN_HIGGS_OPTIONS)}. They will still be sent, but may be ignored.")
                self.__voice_overrides[selected] = overrides
                if overrides:
                    logging.log(self._loglevel, f"Higgs voice '{selected}' overrides: {json.dumps(overrides)}")
            except Exception as e:
                logging.error(f"Higgs voice '{selected}': failed to parse voice.json ({e})")
                self.__voice_overrides[selected] = {}

    # ---------- synthesis ----------

    def _cache_key(self, text: str, options: dict) -> str:
        raw = f"{self.__model_id}|{self.__target_rate}|{self.__current_voice}|{text}|{json.dumps(options, sort_keys=True)}"
        return hashlib.sha1(raw.encode('utf-8')).hexdigest()

    @utils.time_it
    def tts_synthesize(self, voiceline: str, final_voiceline_file: str, synth_options: SynthesizationOptions):
        voiceline = getattr(synth_options, 'tts_text_override', None) or voiceline
        voiceline = normalize_higgs_tags(voiceline)
        voiceline = re.sub(r'\(\s*(<\|[^>]*\|>)\s*\)', r'\1', voiceline)
        voiceline = clean_higgs_fragments(voiceline)

        if not voiceline or not voiceline.strip():
            logging.warning("Higgs: voiceline is empty after cleanup, skipping synthesis")
            return
        if not self.__current_voice:
            logging.error("Higgs: no voice selected, skipping synthesis")
            return

        # --- parameter merge: UI fields -> higgs_data extra JSON -> per-voice voice.json ---
        options = dict(self.__params)
        options.update(self.__voice_overrides.get(self.__current_voice, {}))
        logging.debug(f"Higgs options for '{self.__current_voice}': {json.dumps(options)}")

        # --- cache (random seed must not be part of the key) ---
        cache_options = dict(options)
        if int(cache_options.get("seed", -1) or -1) == -1:
            cache_options.pop("seed", None)
        cache_path = os.path.join(self.__cache_folder, self._cache_key(voiceline, cache_options) + ".wav")
        if self.__cache_enabled and os.path.isfile(cache_path):
            shutil.copy(cache_path, final_voiceline_file)
            return

        ref_wav = os.path.join(self.__voices[self.__current_voice], "sample.wav")
        ref_text = self.__ref_texts.get(self.__current_voice, "")
        plain_voiceline = strip_higgs_tags(voiceline).strip()
        has_tags = bool(plain_voiceline) and plain_voiceline != voiceline.strip()

        response = None
        max_attempts = 1 + self.__max_retries
        for attempt in range(1, max_attempts + 1):
            is_last = attempt == max_attempts
            send_options = dict(options)
            if attempt > 1:
                # Escalate: 'reached max_tokens before EOC' = runaway generation (seed-dependent),
                # so ALWAYS re-roll the seed on retry (same seed + same input = same failure),
                # and double the token budget.
                send_options["max_tokens"] = min(int(send_options.get("max_tokens", 2048) or 2048) * 2, 8192)
                send_options["seed"] = random.randint(0, 2**32 - 1)
            elif not self.__use_default_params and int(send_options.get("seed", -1) or -1) == -1:
                # The server parses seed as unsigned and rejects -1, so roll client-side
                # (identical to the WebUI's _resolve_seed behavior).
                send_options["seed"] = random.randint(0, 2**32 - 1)
            # Final attempt (when tags were in play): drop them - an unlucky tag/emotion
            # combo can itself send generation into a loop.
            text_to_send = plain_voiceline if (is_last and has_tags and attempt > 2) else voiceline

            payload = {
                "model": self.__model_id,
                "input": text_to_send,
                "voice_ref": ref_wav,
                "reference_text": ref_text,
                "response_format": "wav",
                # Generation params are TOP-LEVEL fields (matching the audio.cpp WebUI).
                # Nesting under "options" does NOT work - "options" is a server-startup-config key.
                **send_options,
            }
            try:
                response = requests.post(f"{self.__url}/v1/audio/speech", json=payload, timeout=300)
            except requests.exceptions.RequestException as e:
                logging.error(f"Higgs server request failed: {e}")
                return  # connection-level failure; immediate retry won't help

            if response.status_code == 200 and len(response.content) > 200:
                break
            body = response.text[:300]
            if response.status_code >= 500 and attempt < max_attempts:
                logging.warning(f"Higgs attempt {attempt}/{max_attempts} failed ({response.status_code}: {body}). "
                                f"Retrying with a new seed...")
                continue
            logging.error(f"Higgs server error {response.status_code}: {body}")
            return

        if response is None:
            return

        tmp = final_voiceline_file + ".tmp.wav"
        with open(tmp, 'wb') as f:
            f.write(response.content)
        try:
            self._convert_to_skyrim_format(tmp, final_voiceline_file)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

        if attempt > 1:
            logging.log(self._loglevel, f"Higgs: synthesis succeeded on attempt {attempt}")
        if self.__cache_enabled and os.path.isfile(final_voiceline_file):
            os.makedirs(self.__cache_folder, exist_ok=True)
            shutil.copy(final_voiceline_file, cache_path)

    def _convert_to_skyrim_format(self, input_file: str, output_file: str):
        """Mono 16-bit PCM. Sample rate: SOURCE (Higgs' native 24kHz - plays fine in-game,
        same as Mantella's XTTS path) unless 'Higgs Output Sample Rate' is set to 44100,
        which uses high-quality polyphase resampling when scipy is available."""
        data, samplerate = sf.read(input_file)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if self.__target_rate and samplerate != self.__target_rate:
            try:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(samplerate, self.__target_rate)
                data = resample_poly(data, self.__target_rate // g, samplerate // g)
            except ImportError:
                logging.warning("scipy not in Mantella's venv - linear resample fallback. 'pip install scipy' for better quality.")
                n = max(1, int(len(data) * self.__target_rate / samplerate))
                data = np.interp(np.linspace(0, len(data), n, endpoint=False), np.arange(len(data)), data)
            samplerate = self.__target_rate
        if np.issubdtype(data.dtype, np.floating):
            data_16bit = np.int16(np.clip(data, -1.0, 1.0) * 32767)
        elif not np.issubdtype(data.dtype, np.int16):
            data_16bit = data.astype(np.int16)
        else:
            data_16bit = data
        sf.write(output_file, data_16bit, samplerate, subtype='PCM_16')

    # ---------- server lifecycle ----------

    def _discover_model_id(self) -> str:
        try:
            r = requests.get(f"{self.__url}/v1/models", timeout=5)
            if r.status_code == 200:
                data = r.json()
                models = data.get("data", data if isinstance(data, list) else [])
                ids = [m.get("id", "") for m in models if isinstance(m, dict)]
                for mid in ids:
                    if "higgs" in mid.lower():
                        logging.log(self._loglevel, f"Higgs: using server model id '{mid}'")
                        return mid
                if ids:
                    logging.warning(f"Higgs: no higgs model found on server, found: {ids}. Using first.")
                    return ids[0]
        except Exception as e:
            logging.warning(f"Higgs: model discovery failed ({e}), falling back to 'higgs'")
        return "higgs"

    def _check_server_running(self):
        try:
            r = requests.get(f"{self.__url}/v1/models", timeout=2)
            if r.status_code < 500:
                return
        except requests.exceptions.RequestException:
            pass
        if not (self.__url.startswith('http://127.0.0.1') or self.__url.startswith('http://localhost')):
            return
        logging.log(self._loglevel, 'audio.cpp server not responding. Attempting to launch...')
        self._launch_server()

    def _launch_server(self):
        model_path = os.path.join(self.__server_folder, self.__model_rel.replace('/', os.sep))
        if not os.path.isfile(model_path):
            logging.error(f"Higgs GGUF not found: {model_path}")
            return
        port = self.__url.rsplit(':', 1)[-1].split('/')[0]
        server_cfg = {
            "host": "127.0.0.1", "port": int(port), "backend": self.__backend,
            "models": [{"id": "higgs", "family": "higgs_audio_tts", "path": model_path,
                        "task": "tts", "mode": "offline"}],
        }
        cfg_path = os.path.join(self.__server_folder, "mantella_higgs_server.json")
        with open(cfg_path, 'w', encoding='utf-8') as f:
            json.dump(server_cfg, f, indent=2)

        exe = os.path.join(self.__server_folder, "audiocpp_server.exe")
        Popen(f'"{exe}" --config "{cfg_path}"', cwd=self.__server_folder, shell=True)

        for _ in range(180):
            try:
                if requests.get(f"{self.__url}/v1/models", timeout=2).status_code < 500:
                    return
            except requests.exceptions.RequestException:
                pass
            time.sleep(1)
        logging.error("audio.cpp server did not start within 3 minutes.")
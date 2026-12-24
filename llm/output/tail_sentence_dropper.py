from src.llm.sentence_content import SentenceContent, SentenceTypeEnum


class TailSentenceDropper:
    """Buffers the unsafe tail of a response before TTS.

    Single NPC:
        Drops the final N spoken sentences of the response.

    Multi NPC:
        Earlier speakers are flushed normally. Only the final speaker's trailing
        spoken sentences are dropped.

    Narrations immediately following a dropped spoken sentence are dropped with
    it. Narrations belonging to the retained prefix are preserved.

    At least one spoken sentence from the relevant response/final speaker is
    always retained.
    """

    def __init__(self, count: int, is_multi_npc: bool) -> None:
        self.__count = max(0, int(count))
        self.__is_multi_npc = is_multi_npc
        self.__buffer: list[SentenceContent] = []
        self.__buffer_speaker = None
        self.__dropped_any = False

    @property
    def dropped_any(self) -> bool:
        return self.__dropped_any

    def update_count(self, count: int) -> None:
        self.__count = max(0, int(count))

    @staticmethod
    def __is_spoken(content: SentenceContent) -> bool:
        return (
            content.sentence_type == SentenceTypeEnum.SPEECH
            and bool((content.text or "").strip())
            and not content.is_system_generated_sentence
        )

    def __speech_indices(self) -> list[int]:
        return [
            index
            for index, content in enumerate(self.__buffer)
            if self.__is_spoken(content)
        ]

    def push(self, content: SentenceContent) -> list[SentenceContent]:
        """Accept one parsed content and return contents now safe to emit."""
        if self.__count <= 0:
            return [content]

        # In multi-NPC responses, a speaker change proves that the previous
        # speaker is not the final speaker, so their whole segment is safe.
        if self.__is_multi_npc:
            speaker = content.speaker
            if self.__buffer_speaker is None:
                self.__buffer_speaker = speaker
            elif speaker is not self.__buffer_speaker:
                flushed = self.__buffer
                self.__buffer = []
                self.__buffer_speaker = speaker
                self.__buffer.append(content)
                return flushed + self.__release_safe_prefix()

        self.__buffer.append(content)
        return self.__release_safe_prefix()

    def __release_safe_prefix(self) -> list[SentenceContent]:
        """Release everything before the buffered trailing N speeches."""
        speech_indices = self.__speech_indices()
        if len(speech_indices) <= self.__count:
            return []

        # Everything before the oldest member of the trailing-N group is safe.
        # Narrations after that point remain buffered with their spoken line.
        safe_cutoff = speech_indices[-self.__count]
        ready = self.__buffer[:safe_cutoff]
        self.__buffer = self.__buffer[safe_cutoff:]
        return ready

    def finish(self, drop: bool = True) -> list[SentenceContent]:
        """Flush the buffer, optionally applying the configured trailing drop."""
        if not drop or self.__count <= 0:
            result = self.__buffer
            self.__buffer = []
            return result

        speech_indices = self.__speech_indices()
        if not speech_indices:
            result = self.__buffer
            self.__buffer = []
            return result

        # Keep at least one spoken sentence.
        drop_count = min(self.__count, len(speech_indices) - 1)
        if drop_count <= 0:
            result = self.__buffer
            self.__buffer = []
            return result

        # Drop from the first rejected spoken sentence onward. This also drops
        # narrations attached to rejected lines, but not retained narrations.
        first_dropped_index = speech_indices[-drop_count]
        result = self.__buffer[:first_dropped_index]
        self.__dropped_any = True
        self.__buffer = []
        return result
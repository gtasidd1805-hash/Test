"""src/review_manager.py — Holds an NPC response for manual review before TTS.

Singleton shared between the generation thread (ChatManager), the hotkey
monitor (GameStateManager) and the Gradio 'Response Review' tab.
"""

import threading
from enum import Enum


class ReviewDecision(Enum):
    NONE = 0
    CONFIRM = 1
    REGENERATE = 2
    PLAYER_TURN = 3
    ABORT = 4  # conversation ended / generation stopped while held


class ResponseReviewManager:
    def __init__(self) -> None:
        self.__lock = threading.Lock()
        self.__event = threading.Event()
        self.__decision: ReviewDecision = ReviewDecision.NONE
        self.__pending_text: str = ""
        self.__speaker_name: str = ""
        self.__is_pending: bool = False
        self.__edited_text: str | None = None

    @property
    def is_pending(self) -> bool:
        return self.__is_pending

    @property
    def pending_text(self) -> str:
        return self.__pending_text

    @property
    def speaker_name(self) -> str:
        return self.__speaker_name

    @property
    def edited_text(self) -> str | None:
        return self.__edited_text

    def hold_for_review(self, display_text: str, speaker_name: str) -> ReviewDecision:
        """Called by the generation thread. Blocks until a decision is made."""
        with self.__lock:
            self.__pending_text = display_text
            self.__speaker_name = speaker_name
            self.__edited_text = None
            self.__decision = ReviewDecision.NONE
            self.__is_pending = True
            self.__event.clear()
        self.__event.wait()
        with self.__lock:
            self.__is_pending = False
            self.__pending_text = ""
            decision = self.__decision
            self.__decision = ReviewDecision.NONE
            return decision

    def __resolve(self, decision: ReviewDecision, edited_text: str | None = None) -> bool:
        with self.__lock:
            if not self.__is_pending:
                return False
            self.__decision = decision
            self.__edited_text = edited_text
            self.__event.set()
            return True

    def confirm(self, edited_text: str | None = None) -> bool:
        return self.__resolve(ReviewDecision.CONFIRM, edited_text)

    def regenerate(self) -> bool:
        return self.__resolve(ReviewDecision.REGENERATE)

    def send_back_to_player(self) -> bool:
        return self.__resolve(ReviewDecision.PLAYER_TURN)

    def abort(self) -> bool:
        """Release the hold without queueing anything (conversation ended / stopped)."""
        return self.__resolve(ReviewDecision.ABORT)


_INSTANCE = ResponseReviewManager()

def get_review_manager() -> ResponseReviewManager:
    return _INSTANCE
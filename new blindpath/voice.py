import queue
import threading
from typing import Callable
class VoiceAssistant:
    """Thread-safe voice output powered by pyttsx3 with latest-alert queuing."""
    def __init__(
        self,
        enabled: bool = True,
        rate: int = 175,
        on_speak: Callable[[str], None] | None = None,
    ) -> None:
        self.enabled = enabled
        self._rate = rate
        self._on_speak = on_speak
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        if self.enabled:
            self._worker = threading.Thread(
                target=self._run_loop, name="blindpath-tts", daemon=True
            )
            self._worker.start()
    def speak(self, text: str) -> None:
        """Queue a spoken instruction, replacing any unstarted stale message."""
        cleaned = text.strip()
        if not cleaned:
            return
         if self._on_speak is not None:
            self._on_speak(cleaned)
        if not self.enabled or self._stop_event.is_set():
            return
        # Keep only the newest alert so voice feedback stays real-time.
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(cleaned)
        except queue.Full:
            pass
    def _run_loop(self) -> None:
        engine = None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
        except Exception:
            engine = None
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break
            if engine is not None:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception:
                    pass
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
    def stop(self) -> None:
        """Stop the background TTS worker cleanly."""
        self._stop_event.set()
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
             pass
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
from __future__ import annotations

from typing import Optional

from furhat_realtime_api import FurhatClient


class FurhatInterface:
    """
    High-level wrapper around the Furhat Realtime API.

    Default configuration:
        host = "localhost"

    This is the correct configuration for the current local Furhat setup.
    """

    def __init__(
        self,
        host: str = "localhost",
        auth_key: Optional[str] = None,
    ):
        self.host = host
        self.auth_key = auth_key
        self.client = FurhatClient(host, auth_key)
        self._connected = False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self):
        """
        Connect to the Furhat Realtime API.

        Returns:
            The result returned by FurhatClient.connect().
        """

        if self._connected:
            print(f"[Furhat] Already connected to {self.host}")
            return None

        try:
            result = self.client.connect()
            self._connected = True

            print(f"[Furhat] Connected successfully to {self.host}")

            return result

        except Exception as exc:
            self._connected = False

            raise ConnectionError(
                f"Could not connect to Furhat at '{self.host}': {exc}"
            ) from exc

    def disconnect(self):
        """
        Disconnect from the Furhat Realtime API.
        """

        if not self._connected:
            return None

        try:
            result = self.client.disconnect()
            return result

        finally:
            self._connected = False
            print("[Furhat] Disconnected")

    @property
    def connected(self) -> bool:
        """
        Returns True when the wrapper believes Furhat is connected.
        """
        return self._connected

    def _require_connection(self):
        """
        Make sure Furhat is connected before performing an operation.
        """

        if not self._connected:
            raise RuntimeError(
                "Furhat is not connected. "
                "Call furhat.connect() before using this operation."
            )

    # ------------------------------------------------------------------
    # Speech
    # ------------------------------------------------------------------

    def say(self, text: str):
        """
        Make Furhat speak the supplied text.

        Example:
            furhat.say("Hello, welcome to PitchPal.")
        """

        self._require_connection()

        if not isinstance(text, str):
            raise TypeError("Speech text must be a string.")

        text = text.strip()

        if not text:
            raise ValueError("Speech text cannot be empty.")

        return self.client.request_speak_text(text)

    # ------------------------------------------------------------------
    # Listening
    # ------------------------------------------------------------------

    def listen(self, end_speech_timeout: float = 1.0) -> str:
        """
        Start listening for speech.

        Args:
            end_speech_timeout:
                Amount of time used to determine the end of speech.

        Returns:
            The result returned by the Furhat Realtime API.
        """

        self._require_connection()

        if end_speech_timeout < 0:
            raise ValueError(
                "end_speech_timeout cannot be negative."
            )

        return self.client.request_listen_start(
            end_speech_timeout=end_speech_timeout
        )

    # ------------------------------------------------------------------
    # User attention
    # ------------------------------------------------------------------

    def attend_user(self, user_id: str = "closest"):
        """
        Make Furhat attend to a user.

        Args:
            user_id:
                User identifier.

        The default value "closest" makes Furhat attend to
        the closest detected user.
        """

        self._require_connection()

        if not isinstance(user_id, str):
            raise TypeError("user_id must be a string.")

        user_id = user_id.strip()

        if not user_id:
            raise ValueError("user_id cannot be empty.")

        return self.client.request_attend_user(user_id)

    # ------------------------------------------------------------------
    # Gestures
    # ------------------------------------------------------------------

    def gesture(
        self,
        name: str,
        intensity: float = 1.0,
        duration: float = 1.0,
        wait: bool = False,
    ):
        """
        Trigger a Furhat gesture.

        Args:
            name:
                Name of the gesture.

            intensity:
                Gesture intensity.

            duration:
                Gesture duration in seconds.

            wait:
                Whether to wait for the gesture to finish.
        """

        self._require_connection()

        if not isinstance(name, str):
            raise TypeError("Gesture name must be a string.")

        name = name.strip()

        if not name:
            raise ValueError("Gesture name cannot be empty.")

        if intensity < 0:
            raise ValueError("Gesture intensity cannot be negative.")

        if duration < 0:
            raise ValueError("Gesture duration cannot be negative.")

        return self.client.request_gesture_start(
            name=name,
            intensity=intensity,
            duration=duration,
            wait=wait,
        )

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self):
        """
        Allow:

            with FurhatInterface() as furhat:
                furhat.say("Hello")
        """

        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Automatically disconnect when leaving a with-block.
        """

        self.disconnect()

        return False
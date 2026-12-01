"""Shared notification sound playback for job and model-download completion."""

import logging
import os
import platform

from PySide6.QtCore import QUrl

from app.utils.resource_path import get_resource_path

if platform.system() == "Windows":
    import winsound

logger = logging.getLogger("Sound")

NOTIFICATION_SOUND_RELATIVE_PATH = "resources/sfx/mixkit-positive-notification-951.wav"
_cached_sound_effect = None


def play_notification_sound() -> None:
    """Play Textum's standard notification chime on the current platform."""
    global _cached_sound_effect
    try:
        sound_path = get_resource_path(NOTIFICATION_SOUND_RELATIVE_PATH)

        # On Windows, avoid QtMultimedia native DLL crashes and use winsound.
        if platform.system() == "Windows":
            if os.path.exists(sound_path):
                winsound.PlaySound(
                    sound_path,
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
            else:
                winsound.MessageBeep()
            return

        # Non-Windows: lazy-import QSoundEffect with full guarding.
        if _cached_sound_effect is None:
            from PySide6.QtMultimedia import QSoundEffect

            _cached_sound_effect = QSoundEffect()
            if os.path.exists(sound_path):
                _cached_sound_effect.setSource(QUrl.fromLocalFile(sound_path))
            else:
                _cached_sound_effect.setSource(QUrl.fromLocalFile(""))

        if _cached_sound_effect.source().isValid():
            _cached_sound_effect.play()
    except Exception as exc:
        logger.warning("Failed to play notification sound: %s", exc)

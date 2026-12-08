import os
import json
from pathlib import Path

from app.utils.app_paths import get_app_data_dir


class Settings:
    def __init__(self) -> None:
        self.settings_file = self._get_settings_path()
        self.settings = self._load_settings()

    def _get_settings_path(self) -> Path:
        data_dir = get_app_data_dir()
        os.makedirs(data_dir, exist_ok=True)
        return data_dir / "settings.json"
    
    def _load_settings(self) -> dict:
        if self.settings_file.exists():
            with open(self.settings_file, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and "use_churro3b" in data:
                # Migrate legacy boolean setting to explicit per-category model IDs.
                if "selected_handwritten_model" not in data:
                    data["selected_handwritten_model"] = "churro3b" if bool(data["use_churro3b"]) else "trocr"
                data.setdefault("selected_printed_model", None)
                data.pop("use_churro3b", None)
                with open(self.settings_file, "w") as f:
                    json.dump(data, f, indent=4)
            return data
        
        # Default settings
        default_settings = {
            "working_directory": str(self.settings_file.parent),
            "auto_start_jobs": True,
            "editor_font_size": 12,
            "max_concurrent_jobs": 3,
            "show_review_help_dialog": True,
            "enable_notification_sound": True,
            "enable_download_notification_sound": True,
            "check_for_updates": True,
            "selected_handwritten_model": None,
            "selected_printed_model": None,
        }
        
        # write default settings if not exists
        with open(self.settings_file, "w") as f:
            json.dump(default_settings, f, indent=4)
            
        return default_settings
    
    def save(self) -> None:
        """Save current settings to file."""
        with open(self.settings_file, "w") as f:
            json.dump(self.settings, f, indent=4)
    
    def reload(self) -> None:
        """Reload settings from disk."""
        if self.settings_file.exists():
            with open(self.settings_file, "r") as f:
                self.settings = json.load(f)
    
    @property
    def working_directory(self) -> str:
        return self.settings["working_directory"]
    
    @working_directory.setter
    def working_directory(self, value: str) -> None:
        self.settings["working_directory"] = value
        self.save() 

    @property
    def auto_start_jobs(self) -> bool:
        return self.settings.get("auto_start_jobs", True)

    @auto_start_jobs.setter
    def auto_start_jobs(self, value: bool) -> None:
        self.settings["auto_start_jobs"] = bool(value)
        self.save()

    @property
    def max_concurrent_jobs(self) -> int:
        try:
            value = int(self.settings.get("max_concurrent_jobs", 3))
            return max(1, value)
        except Exception:
            return 3

    @max_concurrent_jobs.setter
    def max_concurrent_jobs(self, value: int) -> None:
        try:
            ivalue = int(value)
        except Exception:
            ivalue = 3
        if ivalue < 1:
            ivalue = 1
        self.settings["max_concurrent_jobs"] = ivalue
        self.save()

    @property
    def editor_font_size(self) -> int:
        try:
            return int(self.settings.get("editor_font_size", 12))
        except Exception:
            return 12

    @editor_font_size.setter
    def editor_font_size(self, value: int) -> None:
        try:
            self.settings["editor_font_size"] = int(value)
        except Exception:
            self.settings["editor_font_size"] = 12
        self.save()

    @property
    def show_review_help_dialog(self) -> bool:
        return self.settings.get("show_review_help_dialog", True)

    @show_review_help_dialog.setter
    def show_review_help_dialog(self, value: bool) -> None:
        self.settings["show_review_help_dialog"] = bool(value)
        self.save()

    @property
    def enable_notification_sound(self) -> bool:
        return self.settings.get("enable_notification_sound", True)

    @enable_notification_sound.setter
    def enable_notification_sound(self, value: bool) -> None:
        self.settings["enable_notification_sound"] = bool(value)
        self.save()

    @property
    def enable_download_notification_sound(self) -> bool:
        return self.settings.get("enable_download_notification_sound", True)

    @enable_download_notification_sound.setter
    def enable_download_notification_sound(self, value: bool) -> None:
        self.settings["enable_download_notification_sound"] = bool(value)
        self.save()

    @property
    def debug_logging(self) -> bool:
        return self.settings.get("debug_logging", False)

    @debug_logging.setter
    def debug_logging(self, value: bool) -> None:
        self.settings["debug_logging"] = bool(value)
        self.save()

    @property
    def check_for_updates(self) -> bool:
        return bool(self.settings.get("check_for_updates", True))

    @check_for_updates.setter
    def check_for_updates(self, value: bool) -> None:
        self.settings["check_for_updates"] = bool(value)
        self.save()

    @property
    def last_update_check_ts(self) -> float:
        try:
            return float(self.settings.get("last_update_check_ts", 0.0))
        except Exception:
            return 0.0

    @last_update_check_ts.setter
    def last_update_check_ts(self, value: float) -> None:
        try:
            self.settings["last_update_check_ts"] = float(value)
        except Exception:
            self.settings["last_update_check_ts"] = 0.0
        self.save()

    @property
    def cached_latest_release(self) -> dict | None:
        value = self.settings.get("cached_latest_release")
        return value if isinstance(value, dict) else None

    @cached_latest_release.setter
    def cached_latest_release(self, value: dict | None) -> None:
        if isinstance(value, dict):
            self.settings["cached_latest_release"] = value
        else:
            self.settings.pop("cached_latest_release", None)
        self.save()

    @property
    def selected_handwritten_model(self) -> str | None:
        """Selected handwritten model ID ('churro3b', 'trocr') or None if unset."""
        if "selected_handwritten_model" in self.settings:
            value = self.settings.get("selected_handwritten_model")
            if value in ("churro3b", "trocr"):
                return value
            return None
        # Backward compatibility for pre-Model-Hub installs that stored use_churro3b.
        if "use_churro3b" in self.settings:
            return "churro3b" if bool(self.settings["use_churro3b"]) else "trocr"
        return None

    @selected_handwritten_model.setter
    def selected_handwritten_model(self, value: str | None) -> None:
        normalized = value if value in ("churro3b", "trocr") else None
        self.settings["selected_handwritten_model"] = normalized
        self.settings.pop("use_churro3b", None)
        self.save()

    @property
    def selected_printed_model(self) -> str | None:
        """Selected printed model ID ('kosmos-2.5') or None if unset."""
        value = self.settings.get("selected_printed_model")
        if value == "kosmos-2.5":
            return value
        return None

    @selected_printed_model.setter
    def selected_printed_model(self, value: str | None) -> None:
        normalized = value if value == "kosmos-2.5" else None
        self.settings["selected_printed_model"] = normalized
        self.save()

    def get_selected_model(self, job_type: str) -> str | None:
        """Return the selected model ID for *job_type* ('printed' or 'handwritten')."""
        if job_type == "handwritten":
            return self.selected_handwritten_model
        if job_type == "printed":
            return self.selected_printed_model
        return None

    def set_selected_model(self, job_type: str, model_id: str | None) -> None:
        """Persist the selected model ID for *job_type* ('printed' or 'handwritten')."""
        if job_type == "handwritten":
            self.selected_handwritten_model = model_id
        elif job_type == "printed":
            self.selected_printed_model = model_id

    @property
    def use_churro3b(self) -> bool:
        """Legacy compatibility shim delegating to selected_handwritten_model."""
        return self.selected_handwritten_model == "churro3b"

    @use_churro3b.setter
    def use_churro3b(self, value: bool) -> None:
        self.selected_handwritten_model = "churro3b" if value else "trocr"

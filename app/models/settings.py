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
                return json.load(f)
        
        # Default settings
        default_settings = {
            "working_directory": str(self.settings_file.parent),
            "auto_start_jobs": True,
            "editor_font_size": 12,
            "max_concurrent_jobs": 3,
            "show_review_help_dialog": True,
            "enable_notification_sound": True,
            "enable_download_notification_sound": True,
            "use_churro3b": True,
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
    def use_churro3b(self) -> bool:
        """Missing keys in existing installs also select Churro."""
        return self.settings.get("use_churro3b", True)

    @use_churro3b.setter
    def use_churro3b(self, value: bool) -> None:
        self.settings["use_churro3b"] = bool(value)
        self.save()

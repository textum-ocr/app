import os
import sys


def get_resource_path(relative_path):
    """Get absolute path to resource, works for both dev and compiled versions"""
    if getattr(sys, 'frozen', False):
        # For compiled executables, resolve symlinks so launchers in ~/.local/bin work
        base_path = os.path.dirname(os.path.realpath(sys.argv[0]))
    else:
        # For development, use the directory containing textum.py (go up two levels from app/utils/)
        base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base_path, relative_path)


def validate_installation():
    """Validate that the application is properly installed and resources are accessible"""
    check_file_path = get_resource_path("resources/check.txt")
    expected_value = "e44a9f90e4ffd4c8ea40"
    
    try:
        if not os.path.exists(check_file_path):
            return False, f"Installation validation file not found at: {check_file_path}"
        
        with open(check_file_path, 'r', encoding='utf-8') as f:
            actual_value = f.read().strip()
        
        if actual_value != expected_value:
            return False, f"Installation validation failed. Expected: {expected_value}, Got: {actual_value}"
        
        return True, "Installation validated successfully"
    
    except Exception as e:
        return False, f"Error reading installation validation file: {e}"

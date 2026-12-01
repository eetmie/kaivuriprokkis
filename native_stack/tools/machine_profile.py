"""The machine profile (configuration_files/profiles/<machine>/profile.yaml): cameras and ROS settings."""
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[2] / 'configuration_files/profiles/jetson'


def load(profile=DEFAULT):
    return yaml.safe_load((Path(profile) / 'profile.yaml').read_text())


def camera(name, profile=DEFAULT):
    """(serial, ir_index, rotate_180) of 'arm' or 'cabin'."""
    c = load(profile)['cameras'][name]
    return c['serial'], int(c['ir_index']), bool(c['rotate_180'])

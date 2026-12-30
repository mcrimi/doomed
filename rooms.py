"""Temporary parameter changes to the installed ViZDoom Take Cover scenario."""

import os
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path

import vizdoom as vzd

CONDITIONS = {
    "original": (False, False),
    "taper": (True, False),
    "fast": (False, True),
    "both": (True, True),
}


def scenario(taper, fast):
    # Keep the encounter script, spawns, textures and lighting from the local install.
    base = (Path(vzd.scenarios_path) / "take_cover.wad").read_bytes()
    magic, count, directory = struct.unpack_from("<4sii", base)
    if magic != b"PWAD":
        raise ValueError("Expected Take Cover PWAD")
    output = bytearray(base[:12])
    entries = []

    def append(name, payload):
        entries.append(struct.pack("<ii8s", len(output), len(payload), name))
        output.extend(payload)

    for i in range(count):
        offset, length, name = struct.unpack_from("<ii8s", base, directory + 16 * i)
        name = name.rstrip(b"\0")
        payload = base[offset : offset + length]
        if taper and name == b"ZNODES":
            continue  # Force the engine to rebuild its geometry index.
        if taper and name == b"TEXTMAP":
            for old, new in [(0, 256), (768, 512)]:
                pat = f"x = -448.000;\ny = {old}.000;".encode()
                if payload.count(pat) != 1:
                    raise ValueError("Unexpected map vertices")
                payload = payload.replace(
                    pat, f"x = -448.000;\ny = {new}.000;".encode()
                )
        append(name, payload)
    if fast:
        append(
            b"DECORATE",
            b"actor FasterBall : DoomImpBall replaces DoomImpBall { Speed 13 }\n",
        )
    struct.pack_into("<ii", output, 4, len(entries), len(output))
    return bytes(output) + b"".join(entries)


@contextmanager
def arena(condition, inspect=False):
    root = Path.cwd()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        os.chdir(tmp)
        game = vzd.DoomGame()
        try:
            game.load_config(str(Path(vzd.scenarios_path) / "take_cover.cfg"))
            if condition != "original":
                path = Path(tmp) / "room.wad"
                path.write_bytes(scenario(*CONDITIONS[condition]))
                game.set_doom_scenario_path(str(path))
            game.set_window_visible(False)
            game.set_sound_enabled(False)
            game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
            game.set_objects_info_enabled(inspect)
            game.set_sectors_info_enabled(inspect)
            game.init()
            yield game
        finally:
            game.close()
            os.chdir(root)

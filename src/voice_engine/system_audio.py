"""The default microphone of Windows, and the virtual cable that gives other programs the converted voice.

A program that does not name a microphone gets the default microphone of Windows. VB-CABLE (free,
vb-audio.com/Cable) is a sound device with two ends: the engine plays the converted voice into the cable,
and the other end is a microphone. When that microphone is the default, all those programs get the
converted voice. Windows has no documented function to set the default device: the Sound settings use the
`IPolicyConfig` interface, and this module uses it too.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes

CABLE_MARK = "VB-Audio Virtual Cable"  # in the name of each end of the cable
ROLES = (0, 1, 2)  # console, multimedia, communications: Windows has a default device for each
_CAPTURE_KEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture"
_ENDPOINT_PREFIX = "{0.0.1.00000000}."  # a capture endpoint: its id is this and the name of its registry key
_NAME = "{a45c254e-df1c-4efd-8020-67d146a850e0},2"  # "Microphone", "CABLE Output"
_ADAPTER = "{b3f8fa53-0004-438e-9003-51a46e139bfc},6"  # "Realtek(R) Audio", "VB-Audio Virtual Cable"
_ACTIVE = 1
_CAPTURE = 1
_ENUMERATOR = ("{BCDE0395-E52F-467C-8E3D-C4579291692E}", "{A95664D2-9614-4F35-A746-DE8DB63617E6}")
_POLICY = ("{870AF99C-171D-4F9E-AF0D-E63DF40C2BC9}", "{F8679F50-850A-41CF-9C72-430F290290C8}")
_GET_DEFAULT, _GET_ID, _SET_DEFAULT, _RELEASE = 4, 5, 13, 2  # positions in the function tables


class _Guid(ctypes.Structure):
    _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]


def _guid(text: str) -> _Guid:
    guid = _Guid()
    ctypes.oledll.ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(guid))
    return guid


def _in_own_thread(work):
    """Run `work` in a thread of its own and give its result.

    The Windows functions need COM in the thread that calls them. The thread of the caller keeps its own
    COM state: the sound library does not open a device after a different COM mode came to its thread."""
    outcome: list = []

    def run() -> None:
        ole32 = ctypes.oledll.ole32
        ole32.CoInitializeEx(None, 0)
        try:
            outcome.append((work(), None))
        except OSError as failure:
            outcome.append((None, failure))
        finally:
            ole32.CoUninitialize()

    thread = threading.Thread(target=run, name="windows-audio-settings")
    thread.start()
    thread.join()
    value, failure = outcome[0]
    if failure is not None:
        raise failure
    return value


def _create(ids: tuple[str, str]) -> ctypes.c_void_p:
    ole32 = ctypes.oledll.ole32
    pointer = ctypes.c_void_p()
    ole32.CoCreateInstance(ctypes.byref(_guid(ids[0])), None, 23, ctypes.byref(_guid(ids[1])), ctypes.byref(pointer))
    return pointer


def _call(pointer: ctypes.c_void_p, position: int, *arguments, types: tuple = (), result=ctypes.HRESULT):
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *types)(table[position])(pointer, *arguments)


def _release(pointer: ctypes.c_void_p) -> None:
    _call(pointer, _RELEASE, result=ctypes.c_ulong)


def _capture_endpoints() -> list[tuple[str, str, str]]:
    """(endpoint id, name, adapter name) of each microphone that is connected and enabled."""
    import winreg

    found = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _CAPTURE_KEY)
    except OSError:
        return found
    with root:
        for number in range(winreg.QueryInfoKey(root)[0]):
            key_name = winreg.EnumKey(root, number)
            try:
                with winreg.OpenKey(root, key_name) as key:
                    if winreg.QueryValueEx(key, "DeviceState")[0] != _ACTIVE:
                        continue
                with winreg.OpenKey(root, key_name + r"\Properties") as properties:
                    name = str(winreg.QueryValueEx(properties, _NAME)[0])
                    adapter = str(winreg.QueryValueEx(properties, _ADAPTER)[0])
            except OSError:
                continue
            found.append((_ENDPOINT_PREFIX + key_name, name, adapter))
    return found


def cable_microphone() -> str:
    """The endpoint id of the microphone end of the virtual cable, or "" when the cable is not installed."""
    if sys.platform != "win32":
        return ""
    return next((endpoint for endpoint, _, adapter in _capture_endpoints() if CABLE_MARK in adapter), "")


def microphone_name(endpoint: str) -> str:
    return next((f"{name} ({adapter})" for known, name, adapter in _capture_endpoints() if known == endpoint), "")


def default_microphones() -> list[str]:
    """The endpoint id of the default microphone for each of ROLES. "" where Windows has none."""
    return _in_own_thread(_default_microphones)


def _default_microphones() -> list[str]:
    enumerator = _create(_ENUMERATOR)
    try:
        found = []
        for role in ROLES:
            device = ctypes.c_void_p()
            try:
                _call(enumerator, _GET_DEFAULT, _CAPTURE, role, ctypes.byref(device),
                      types=(ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)))
            except OSError:
                found.append("")  # no microphone
                continue
            text = ctypes.c_void_p()
            _call(device, _GET_ID, ctypes.byref(text), types=(ctypes.POINTER(ctypes.c_void_p),))
            found.append(ctypes.wstring_at(text.value))
            ctypes.windll.ole32.CoTaskMemFree(text)
            _release(device)
        return found
    finally:
        _release(enumerator)


def set_default_microphones(endpoints: list[str]) -> None:
    """Make `endpoints` the default microphones, one for each of ROLES. "" keeps the default of that role."""
    _in_own_thread(lambda: _set_default_microphones(endpoints))


def _set_default_microphones(endpoints: list[str]) -> None:
    policy = _create(_POLICY)
    try:
        for role, endpoint in zip(ROLES, endpoints):
            if endpoint:
                _call(policy, _SET_DEFAULT, endpoint, role, types=(ctypes.c_wchar_p, ctypes.c_int))
    finally:
        _release(policy)

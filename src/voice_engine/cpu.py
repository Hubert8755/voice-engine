"""Windows scheduling controls for the inference thread.

Measured on a Core Ultra 7 255U: one thread pinned to a performance core runs
the int8 model in 14 ms per 160 ms of audio. The same thread left to the
scheduler takes 22 ms, and four threads take 33 ms. Pinning is thus the largest
single speed setting in this engine.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys

_WINDOWS = sys.platform == "win32"


class _CpuSet(ctypes.Structure):
    _fields_ = [
        ("Id", wt.DWORD),
        ("Group", wt.WORD),
        ("LogicalProcessorIndex", ctypes.c_ubyte),
        ("CoreIndex", ctypes.c_ubyte),
        ("LastLevelCacheIndex", ctypes.c_ubyte),
        ("NumaNodeIndex", ctypes.c_ubyte),
        ("EfficiencyClass", ctypes.c_ubyte),
        ("AllFlags", ctypes.c_ubyte),
        ("Reserved", wt.DWORD),
        ("AllocationTag", ctypes.c_uint64),
    ]


class _CpuSetInfo(ctypes.Structure):
    _fields_ = [("Size", wt.DWORD), ("Type", wt.DWORD), ("CpuSet", _CpuSet)]


class _PowerThrottling(ctypes.Structure):
    _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]


def performance_cores() -> list[int]:
    """Return one logical processor index for each performance core.

    A performance core has the highest EfficiencyClass. When a core has two
    hardware threads, only the first is returned, because the second shares
    the core and gives no more speed to a single inference thread.
    """
    sets = _cpu_sets()
    if not sets:
        return []
    top = max(efficiency for efficiency, _, _ in sets)
    first_thread_of_core: dict[int, int] = {}
    for efficiency, core, logical in sets:
        if efficiency == top:
            first_thread_of_core.setdefault(core, logical)
    return sorted(first_thread_of_core.values())


def _cpu_sets() -> list[tuple[int, int, int]]:
    """The efficiency class, the core index, and the logical processor index of each logical processor."""
    if not _WINDOWS:
        return []
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    needed = wt.ULONG(0)
    kernel32.GetSystemCpuSetInformation(None, 0, ctypes.byref(needed), None, 0)
    buffer = (ctypes.c_ubyte * needed.value)()
    if not kernel32.GetSystemCpuSetInformation(buffer, needed.value, ctypes.byref(needed), None, 0):
        return []
    sets = []
    offset = 0
    while offset < needed.value:
        info = _CpuSetInfo.from_buffer(buffer, offset)
        sets.append((info.CpuSet.EfficiencyClass, info.CpuSet.CoreIndex, info.CpuSet.LogicalProcessorIndex))
        offset += info.Size
    return sets


def leave_performance_cores() -> bool:
    """Keep this process off the performance cores. For long work at the same time as a live voice, which uses those cores."""
    sets = _cpu_sets()
    top = max((efficiency for efficiency, _, _ in sets), default=0)
    mask = sum(1 << logical for efficiency, _, logical in sets if efficiency < top)
    if not mask:  # all the cores are equal
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    kernel32.SetProcessAffinityMask.argtypes = [wt.HANDLE, ctypes.c_size_t]
    return bool(kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask))


def pin_current_thread(logical_processor: int) -> bool:
    """Bind the calling thread to one logical processor."""
    if not _WINDOWS:
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentThread.restype = wt.HANDLE
    kernel32.SetThreadAffinityMask.argtypes = [wt.HANDLE, ctypes.c_size_t]
    kernel32.SetThreadAffinityMask.restype = ctypes.c_size_t
    return bool(kernel32.SetThreadAffinityMask(kernel32.GetCurrentThread(), 1 << logical_processor))


def raise_current_thread_priority() -> bool:
    """Register the calling thread with the Windows multimedia scheduler.

    The "Pro Audio" task gives the thread a real-time priority band, so that a
    background program cannot delay an audio block.
    """
    if not _WINDOWS:
        return False
    avrt = ctypes.WinDLL("avrt", use_last_error=True)
    avrt.AvSetMmThreadCharacteristicsW.argtypes = [wt.LPCWSTR, ctypes.POINTER(wt.DWORD)]
    avrt.AvSetMmThreadCharacteristicsW.restype = wt.HANDLE
    task_index = wt.DWORD(0)
    return bool(avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ctypes.byref(task_index)))


def disable_power_throttling() -> bool:
    """Tell Windows not to put this process in the efficiency (EcoQoS) mode.

    Windows can throttle a process whose window is not in the foreground. A
    voice changer usually runs behind the program that uses the voice.
    """
    if not _WINDOWS:
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    kernel32.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    process_power_throttling = 4
    execution_speed, ignore_timer_resolution = 0x1, 0x4
    # Windows 10 does not know the timer-resolution flag and refuses a request that contains it.
    for control in (execution_speed | ignore_timer_resolution, execution_speed):
        state = _PowerThrottling(1, control, 0)
        if kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(), process_power_throttling, ctypes.byref(state), ctypes.sizeof(state)
        ):
            return True
    return False


def lower_process_priority() -> bool:
    """Below-normal priority for this process. For measurements that run for minutes next to other work."""
    if not _WINDOWS:
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    kernel32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
    below_normal = 0x4000
    return bool(kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), below_normal))

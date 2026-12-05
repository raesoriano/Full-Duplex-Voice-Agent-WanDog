"""The mic and speaker pins must survive a reboot.

On 2026-12-05 the Pi rebooted and the two USB dongles swapped PortAudio
index. config.py had `INPUT_DEVICE_INDEX = 0` hard-coded, so the mic landed
on the speaker -- a card with a capture PCM but zero capture channels. The
stream opened, sat in RUNNING, and delivered nothing, so the VAD never fired
and the agent logged no `user_started` at all. It looked like a dead ASR.

These tests pin the invariant that was missing: whatever index we hand to
PortAudio must actually support the direction we are about to use. They skip
when no audio hardware is present (CI), because the bug is about hardware
enumeration and cannot be simulated without it.
"""

from __future__ import annotations

import pytest

import config


def _pyaudio():
    pyaudio = pytest.importorskip("pyaudio")
    return pyaudio.PyAudio()


def test_input_index_can_capture():
    """The mic index must point at a device with >= 1 input channel."""
    pa = _pyaudio()
    try:
        idx = config.INPUT_DEVICE_INDEX
        if idx is None:
            pytest.skip("no pinned input device; system default in use")
        info = pa.get_device_info_by_index(idx)
        assert int(info["maxInputChannels"]) >= 1, (
            f"INPUT_DEVICE_INDEX={idx} is {info['name']!r}, which has "
            f"{info['maxInputChannels']} capture channels -- the agent would "
            "open it, receive silence, and never fire the VAD"
        )
    finally:
        pa.terminate()


def test_output_index_can_play():
    """The speaker index must point at a device with >= 1 output channel."""
    pa = _pyaudio()
    try:
        idx = config.OUTPUT_DEVICE_INDEX
        if idx is None:
            pytest.skip("no pinned output device; system default in use")
        info = pa.get_device_info_by_index(idx)
        assert int(info["maxOutputChannels"]) >= 1, (
            f"OUTPUT_DEVICE_INDEX={idx} is {info['name']!r}, which has "
            f"{info['maxOutputChannels']} playback channels"
        )
    finally:
        pa.terminate()


def test_mic_and_speaker_are_different_devices():
    """One device cannot be both ends of a duplex conversation."""
    if config.INPUT_DEVICE_INDEX is None or config.OUTPUT_DEVICE_INDEX is None:
        pytest.skip("at least one side uses the system default")
    assert config.INPUT_DEVICE_INDEX != config.OUTPUT_DEVICE_INDEX


def test_mic_card_matches_the_mic_device():
    """MIC_CARD is read for gain, so it must name the mic's card, not the speaker's.

    It was hard-coded to "2"; after the reboot card 2 was the speaker, so the
    startup log reported playback volume as if it were mic gain.
    """
    pa = _pyaudio()
    try:
        idx = config.INPUT_DEVICE_INDEX
        if idx is None or not config.MIC_CARD:
            pytest.skip("no pinned mic or gain reporting disabled")
        name = str(pa.get_device_info_by_index(idx)["name"])
        assert f"hw:{config.MIC_CARD}," in name, (
            f"MIC_CARD={config.MIC_CARD!r} but the mic is {name!r}"
        )
    finally:
        pa.terminate()


def test_resolver_rejects_playback_only_device():
    """_find_device(want_input=True) must never return an output-only card.

    This is the regression itself: the resolver has to filter on capability,
    so that a swapped bus changes nothing.
    """
    pa = _pyaudio()
    try:
        idx = config._find_device(config._MIC_HINTS, want_input=True)
        if idx is None:
            pytest.skip("no mic matching the known names is attached")
        info = pa.get_device_info_by_index(idx)
        assert int(info["maxInputChannels"]) >= 1
    finally:
        pa.terminate()

"""ATCDevice: telling the chip family apart, and not sending a Telink image to a Realtek tag."""

from unittest.mock import AsyncMock, patch

import pytest
from conftest import build_display_info_response, build_dynamic_config_response

from py_atc_ble_oepl import ATCDevice, ATCFirmware, ATCProtocol, Chip, FirmwareError


class _ScriptedConnection:
    """Answers commands in the order the test gives the responses."""

    mac_address = "AA:BB:CC:DD:EE:FF"

    def __init__(self, *responses: bytes) -> None:
        self.protocol = ATCProtocol()
        self._responses = list(responses)

    async def write_command_with_response(self, _command: bytes) -> bytes:
        return self._responses.pop(0)


async def _interrogated(*responses: bytes) -> ATCDevice:
    device = ATCDevice("AA:BB:CC:DD:EE:FF", auto_interrogate=False)
    device._connection = _ScriptedConnection(*responses)  # type: ignore[assignment]
    await device.interrogate()
    return device


def _telink() -> tuple[bytes, bytes]:
    return build_display_info_response(296, 128, 2), build_dynamic_config_response()


def _realtek() -> tuple[bytes, bytes]:
    # The Realtek firmware answers 0x0011 with the 0x0005 payload.
    info = build_display_info_response(792, 272, 2)
    return info, info


def test_chip_unknown_before_interrogation():
    assert ATCDevice("AA:BB:CC:DD:EE:FF").chip is None


async def test_telink_tag():
    device = await _interrogated(*_telink())
    assert device.chip is Chip.TELINK


async def test_realtek_tag():
    device = await _interrogated(*_realtek())
    assert device.chip is Chip.REALTEK


async def test_update_firmware_refuses_realtek_tag():
    device = await _interrogated(*_realtek())
    with patch("py_atc_ble_oepl.device.BLEImageUploader") as uploader:
        with pytest.raises(FirmwareError, match="Realtek"):
            await device.update_firmware(ATCFirmware(b"image", 88))
    uploader.assert_not_called()


async def test_update_firmware_sends_to_telink_tag():
    device = await _interrogated(*_telink())
    with patch("py_atc_ble_oepl.device.BLEImageUploader") as uploader:
        uploader.return_value.upload_firmware = AsyncMock()
        await device.update_firmware(ATCFirmware(b"image", 88))
    uploader.return_value.upload_firmware.assert_awaited_once_with(b"image")

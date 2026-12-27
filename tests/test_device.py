"""ATCDevice: telling the chip family apart, and not sending a Telink image to a Realtek tag."""

from unittest.mock import AsyncMock, patch

import pytest
from conftest import build_display_info_response, build_dynamic_config_response

from py_atc_ble_oepl import (
    ATCDevice,
    ATCFirmware,
    ATCProtocol,
    BLETimeoutError,
    Chip,
    FirmwareError,
)


class _ScriptedConnection:
    """Answers commands in the order the test gives the responses.

    An entry that is an exception is raised instead, standing in for a tag
    that does not answer at all.
    """

    mac_address = "AA:BB:CC:DD:EE:FF"
    device_name: str | None = None

    def __init__(self, *responses: bytes | Exception) -> None:
        self.protocol = ATCProtocol()
        self._responses = list(responses)

    async def write_command_with_response(self, _command: bytes) -> bytes:
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


async def _interrogated(*responses: bytes | Exception, name: str | None = None) -> ATCDevice:
    device = ATCDevice("AA:BB:CC:DD:EE:FF", auto_interrogate=False)
    connection = _ScriptedConnection(*responses)
    connection.device_name = name
    device._connection = connection  # type: ignore[assignment]
    await device.interrogate()
    return device


def _telink() -> tuple[bytes, bytes]:
    return build_display_info_response(296, 128, 2), build_dynamic_config_response()


def _realtek() -> tuple[bytes, bytes]:
    # The Realtek firmware answers 0x0011 with the 0x0005 payload.
    info = build_display_info_response(792, 272, 2)
    return info, info


def _no_answer() -> tuple[bytes, BLETimeoutError]:
    # Firmware without the 0x0011 read: the display info comes back and the
    # dynamic-config read is never answered.
    return (
        build_display_info_response(296, 152, 3),
        BLETimeoutError("No response received from AA:BB:CC:DD:EE:FF within 10.0s"),
    )


def test_chip_unknown_before_interrogation():
    assert ATCDevice("AA:BB:CC:DD:EE:FF").chip is None


async def test_telink_tag():
    device = await _interrogated(*_telink())
    assert device.chip is Chip.TELINK


async def test_realtek_tag():
    device = await _interrogated(*_realtek())
    assert device.chip is Chip.REALTEK


async def test_realtek_tag_named_rtl():
    device = await _interrogated(*_realtek(), name="RTL_DF4743")
    assert device.chip is Chip.REALTEK


async def test_no_answer_from_named_atc_tag_is_telink():
    # The 0x0011 read is never answered, but the name says ATC_BLE_OEPL.
    device = await _interrogated(*_no_answer(), name="ATC_DF4743")
    assert device.device_config is None
    assert device.chip is Chip.TELINK


async def test_no_answer_without_name_keeps_realtek_reading():
    # Nothing to tell the families apart: the stub's old reading stands.
    device = await _interrogated(*_no_answer())
    assert device.device_config is None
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

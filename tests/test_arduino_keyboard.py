"""Unit tests for the Arduino HID keyboard driver with a fake serial port.

Constructs the driver through its real __init__ (serial.Serial patched) so the
boot reset frame, the key-mask protocol, error wrapping and close() cleanup are
all exercised without hardware.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.hardware.arduino_keyboard import ArduinoKeyDriver  # noqa: E402


class _FakeSerial:
    """Records writes; reads raise once the port is closed."""

    def __init__(self, fail_write: bool = False) -> None:
        self.in_waiting = 0
        self.writes: list[bytes] = []
        self.input_resets = 0
        self.closed = False
        self.fail_write = fail_write

    def write(self, data: bytes) -> int:
        if self.fail_write or self.closed:
            raise OSError("port is gone")
        self.writes.append(bytes(data))
        return len(data)

    def reset_input_buffer(self) -> None:
        self.input_resets += 1

    def close(self) -> None:
        self.closed = True


class TestArduinoKeyDriver(unittest.TestCase):
    def _driver(self, serial_obj: _FakeSerial) -> ArduinoKeyDriver:
        with patch("serial.Serial", return_value=serial_obj) as serial_cls:
            driver = ArduinoKeyDriver("COM7", baud=9600, timeout=0.5)
        serial_cls.assert_called_once_with("COM7", 9600, timeout=0.5, write_timeout=0.5)
        return driver

    def test_init_reset_release_and_close_cleanup(self):
        serial_obj = _FakeSerial()

        driver = self._driver(serial_obj)

        self.assertEqual(serial_obj.writes, [bytes([ArduinoKeyDriver.RESET])])
        self.assertEqual(driver.held(), [])

        # A failing reset write at boot must not prevent the driver from opening.
        failing = _FakeSerial(fail_write=True)
        tolerant = self._driver(failing)
        self.assertEqual(failing.writes, [])
        self.assertEqual(tolerant.held(), [])

        # release_all() clears tracked keys and sends the zero mask.
        driver.set_state({"W": True, "SPACE": True})
        driver.release_all()
        self.assertEqual(serial_obj.writes[-1], b"\x00")
        self.assertEqual(driver.held(), [])

        # close() releases held keys and closes the port.
        driver.set_state({"W": True})
        serial_obj.writes.clear()
        driver.close()
        self.assertEqual(serial_obj.writes, [b"\x00"])
        self.assertTrue(serial_obj.closed)

        # close() still closes the port when release_all() fails, and swallows
        # errors from the port's own close().
        second = _FakeSerial(fail_write=True)
        driver2 = self._driver(second)
        close_mock = MagicMock(side_effect=OSError("already closed"))
        with patch.object(second, "close", close_mock):
            driver2.close()
        close_mock.assert_called_once()

    def test_set_state_composes_masks_drains_input_and_wraps_errors(self):
        serial_obj = _FakeSerial()
        driver = self._driver(serial_obj)
        serial_obj.writes.clear()

        # Unknown keys are ignored; active keys are OR-ed into the byte mask.
        driver.set_state({"W": True, "D": True, "SPACE": False, "UNKNOWN": True})
        self.assertEqual(serial_obj.writes, [bytes([0x01 | 0x08])])
        self.assertEqual(driver.held(), ["W", "D"])

        # Keys omitted from the next call are released in the mask and in held().
        driver.set_state({"D": True, "SPACE": True})
        self.assertEqual(serial_obj.writes[-1], bytes([0x08 | 0x10]))
        self.assertEqual(driver.held(), ["D", "SPACE"])

        # Pending input bytes are drained before the next write.
        serial_obj.in_waiting = 3
        driver._write(0x04)
        self.assertEqual(serial_obj.input_resets, 1)
        self.assertEqual(serial_obj.writes[-1], bytes([0x04]))
        serial_obj.in_waiting = 0
        driver._write(0x00)
        self.assertEqual(serial_obj.input_resets, 1)

        # A serial write failure is wrapped with the port name and cause.
        serial_obj.fail_write = True
        with self.assertRaises(OSError) as ctx:
            driver.set_state({"W": True})
        message = str(ctx.exception)
        self.assertIn("COM7", message)
        self.assertIn("arduino is connected", message)
        self.assertIsInstance(ctx.exception.__cause__, OSError)


if __name__ == "__main__":
    unittest.main()

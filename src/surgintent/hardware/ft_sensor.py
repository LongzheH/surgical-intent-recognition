"""Drivers for the KunWei KWR46A/KWR75B six-axis F/T sensors.

Frame format (28 bytes)::

    0x48 0xAA | Fx Fy Fz Mx My Mz (6 x float32, little-endian) | 0x0D 0x0A

A single, unit-tested :func:`parse_frames` handles resync on corrupted bytes
and is shared by the serial, UDP and replay sources.
"""
from __future__ import annotations

import socket
import struct
import time
from pathlib import Path
from typing import Iterator, Protocol

import numpy as np

HEADER, FOOTER = b"\x48\xAA", b"\x0D\x0A"
FRAME_LEN = 28
CMD_START, CMD_STOP = bytes.fromhex("48aa0d0a"), bytes.fromhex("43aa0d0a")
_PAYLOAD = struct.Struct("<6f")


def encode_frame(wrench) -> bytes:
    return HEADER + _PAYLOAD.pack(*map(float, wrench)) + FOOTER


def parse_frames(buf: bytearray) -> list[np.ndarray]:
    """Extract all complete frames from ``buf`` (consumed in place).

    Garbage bytes before a valid header/footer pair are discarded; an incomplete
    trailing frame is left in the buffer for the next call.
    """
    out = []
    while True:
        start = buf.find(HEADER)
        if start < 0:
            # keep a possible half header at the very end
            del buf[: max(len(buf) - 1, 0)]
            return out
        if start:
            del buf[:start]
        if len(buf) < FRAME_LEN:
            return out
        if buf[26:28] != FOOTER:
            del buf[:1]  # false header, resync
            continue
        out.append(np.array(_PAYLOAD.unpack_from(buf, 2), dtype=np.float32))
        del buf[:FRAME_LEN]


class FTSensor(Protocol):
    def start(self) -> None: ...
    def read(self) -> list[np.ndarray]: ...
    def stop(self) -> None: ...


class SerialFTSensor:
    def __init__(self, port: str = "COM4", baud: int = 460800):
        import serial  # pyserial, optional dependency

        self.ser = serial.Serial(port, baud, timeout=0.01)
        self.buf = bytearray()

    def start(self):
        self.ser.write(CMD_START)

    def read(self):
        n = self.ser.in_waiting
        if n:
            self.buf.extend(self.ser.read(n))
        return parse_frames(self.buf)

    def stop(self):
        self.ser.write(CMD_STOP)
        self.ser.close()


class UdpFTSensor:
    def __init__(self, sensor_addr=("192.168.1.101", 5152), local_addr=("192.168.1.100", 8886)):
        self.sensor_addr = sensor_addr
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(local_addr)
        self.sock.setblocking(False)
        self.buf = bytearray()

    def start(self):
        self.sock.sendto(CMD_START, self.sensor_addr)

    def read(self):
        try:
            while True:
                data, addr = self.sock.recvfrom(4096)
                if addr == self.sensor_addr:
                    self.buf.extend(data)
        except BlockingIOError:
            pass
        return parse_frames(self.buf)

    def stop(self):
        self.sock.sendto(CMD_STOP, self.sensor_addr)
        self.sock.close()


class ReplayFTSensor:
    """Replays a recorded CSV at (optionally) real-time speed – for demos and CI."""

    def __init__(self, csv_path: str | Path, rate_hz: float = 1000.0, realtime: bool = False, chunk: int = 5):
        import pandas as pd

        df = pd.read_csv(csv_path)
        self.data = df.iloc[:, :6].to_numpy(np.float32)
        self.labels = df["Direction"].to_numpy() if "Direction" in df else None
        self.rate, self.realtime, self.chunk, self.i = rate_hz, realtime, chunk, 0

    def start(self):
        self.t0 = time.perf_counter()

    def read(self):
        if self.i >= len(self.data):
            raise StopIteration
        j = min(self.i + self.chunk, len(self.data))
        if self.realtime:
            target = self.t0 + j / self.rate
            while time.perf_counter() < target:
                time.sleep(0.0005)
        out = list(self.data[self.i : j])
        self.i = j
        return out

    def stop(self):
        pass

    def __iter__(self) -> Iterator[np.ndarray]:
        self.start()
        try:
            while True:
                yield from self.read()
        except StopIteration:
            return

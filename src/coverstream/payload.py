"""Payload layer: AES-256-GCM encryption, Reed-Solomon coding and bit packing.

A message of ``L`` channel bits (default 1,024 = 128 bytes) carries
    RS_n,k( nonce(12) || ciphertext || tag(16) )
with n = L / 8 bytes and k = n - nsym. The plaintext capacity is k - 28 bytes.
The network only ever sees channel bits; training uses uniform random bits, which is the
distribution of an AES-GCM ciphertext under IND-CPA (the security argument of the paper).
Encryption is standard AES-256-GCM from ``cryptography``; nothing here is new cryptography.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

NONCE, TAG = 12, 16


def bytes_to_bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8)).astype(np.uint8)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8).reshape(-1)).tobytes()


@dataclass
class PayloadCodec:
    n_bits: int = 1024
    nsym: int = 64          # RS parity bytes; corrects up to nsym // 2 byte errors
    key: Optional[bytes] = None

    def __post_init__(self):
        if self.n_bits % 8:
            raise ValueError("n_bits must be a multiple of 8")
        self.n = self.n_bits // 8
        self.k = self.n - self.nsym
        if self.n > 255:
            raise ValueError("one RS codeword over GF(256) holds at most 255 bytes")
        if self.k <= NONCE + TAG:
            raise ValueError("no room for plaintext")
        if self.key is None:
            self.key = os.urandom(32)
        if len(self.key) != 32:
            raise ValueError("AES-256 needs a 32-byte key")

    @property
    def plaintext_bytes(self) -> int:
        return self.k - NONCE - TAG

    def _rs(self):
        import reedsolo

        return reedsolo.RSCodec(self.nsym, nsize=self.n)

    def encode(self, plaintext: bytes, nonce: Optional[bytes] = None, encrypt: bool = True) -> np.ndarray:
        """plaintext (zero-padded to capacity) -> channel bits (n_bits,).
        ``encrypt=False`` (ablation only) embeds the padded plaintext and zero nonce/tag fields."""
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if len(plaintext) > self.plaintext_bytes:
            raise ValueError(f"plaintext longer than {self.plaintext_bytes} bytes")
        pt = plaintext.ljust(self.plaintext_bytes, b"\0")
        if encrypt:
            nonce = nonce or os.urandom(NONCE)
            body = nonce + AESGCM(self.key).encrypt(nonce, pt, None)
        else:
            body = bytes(NONCE) + pt + bytes(TAG)
        cw = bytes(self._rs().encode(body))
        assert len(cw) == self.n
        return bytes_to_bits(cw)

    def decode(self, bits: np.ndarray, encrypt: bool = True) -> Tuple[Optional[bytes], dict]:
        """channel bits -> (plaintext or None, info). Fails closed: a wrong tag returns None."""
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from reedsolo import ReedSolomonError

        cw = bits_to_bytes((np.asarray(bits) > 0.5).astype(np.uint8))
        try:
            body, _, errata = self._rs().decode(cw)
            nerr = len(errata)
        except ReedSolomonError:
            return None, {"rs_ok": False, "auth_ok": False, "byte_errors": None}
        body = bytes(body)
        if not encrypt:
            return body[NONCE:NONCE + self.plaintext_bytes], {"rs_ok": True, "auth_ok": None, "byte_errors": nerr}
        try:
            pt = AESGCM(self.key).decrypt(body[:NONCE], body[NONCE:], None)
        except InvalidTag:
            return None, {"rs_ok": True, "auth_ok": False, "byte_errors": nerr}
        return pt, {"rs_ok": True, "auth_ok": True, "byte_errors": nerr}


def random_bits(batch: int, n_bits: int, generator=None, device=None):
    """Uniform channel bits as a float tensor (B, n_bits) in {0, 1}."""
    import torch

    b = torch.randint(0, 2, (batch, n_bits), generator=generator).float()
    return b.to(device) if device is not None else b


def text_bits(batch: int, n_bits: int, seed: int = 0):
    """Structured (unencrypted) payload for the +/-AES ablation: UTF-8 English text
    windows, the kind of payload a bolt-on scheme would embed. Biased bits (ASCII MSB = 0)."""
    import torch

    corpus = (b"The quick brown fox jumps over the lazy dog. Meeting moved to nine tomorrow; bring the "
              b"signed forms and the second set of keys. All transfers confirmed by the usual channel. ") * 8
    rng = np.random.default_rng(seed)
    nb = n_bits // 8
    out = np.empty((batch, n_bits), dtype=np.float32)
    for i in range(batch):
        s = rng.integers(0, len(corpus) - nb)
        out[i] = bytes_to_bits(corpus[s:s + nb])
    return torch.from_numpy(out)

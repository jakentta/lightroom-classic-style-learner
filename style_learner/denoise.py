"""Lightroom's AI Denoise, written so that an XMP file can ask for it.

Lightroom keeps Denoise as a filter. Its settings are a small XMP packet, packed with zlib
and written in Adobe's own 85-letter code, under a name made from its MD5 digest. This
was read from an XMP file that Lightroom wrote itself (Save Metadata to File), and the
code below gives the very same bytes for the same amount.

The rest of what Lightroom writes there (the "Images" part) belongs to the one photo that
was denoised, so it is left out. Lightroom must then work Denoise out for the new photo.
"""

from __future__ import annotations

import hashlib
import struct
import zlib

ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#"
PACKET = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000 1.000000, '
    '0000/00/00-00:00:00        ">\n'
    ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
    '  <rdf:Description rdf:about=""\n'
    '    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"\n'
    '   crs:Details="False"\n'
    '   crs:SuperResolution="1/1"\n'
    '   crs:Denoise="True"\n'
    '   crs:DenoiseLumaAmount="{amount}"\n'
    '   crs:UpstreamWasBaked="False"\n'
    '   crs:UseNonRawDenoise="False"/>\n'
    ' </rdf:RDF>\n'
    '</x:xmpmeta>\n')
# As in Lightroom Classic 16.
FILTER = {"Name": "Enhance", "Title": "$$$/CRaw/Filter/Title/Denoise=Denoise", "FilterID": 1,
          "MinDisplayVersion": 285212672, "MinEditVersion": 285212672, "OrderIndexN": 100000,
          "OrderIndexD": 1}


def encode(data: bytes) -> str:
    """Adobe's way of writing bytes as text: 4 bytes become 5 letters, lowest first."""
    letters = []
    for start in range(0, len(data), 4):
        chunk = data[start:start + 4]
        number = int.from_bytes(chunk.ljust(4, b"\0"), "little")
        digits = []
        for _ in range(5):
            digits.append(ALPHABET[number % 85])
            number //= 85
        letters += digits if len(chunk) == 4 else digits[:len(chunk) + 1]
    return "".join(letters)


def decode(text: str) -> bytes:
    data = bytearray()
    for start in range(0, len(text), 5):
        group = text[start:start + 5]
        number = sum(ALPHABET.index(letter) * 85**k for k, letter in enumerate(group))
        data += number.to_bytes(4, "little")[:4 if len(group) == 5 else len(group) - 1]
    return bytes(data)


def table(amount: int) -> tuple[str, str]:
    """The name (MD5 digest) and the text of the settings of a Denoise of this amount."""
    packet = PACKET.format(amount=int(amount)).encode("utf-8")
    data = struct.pack("<4I", 3, 1, 1, len(packet)) + packet
    digest = hashlib.md5(data).hexdigest().upper()
    return digest, encode(len(data).to_bytes(4, "little") + zlib.compress(data, 6))


def amount_of(text: str) -> int | None:
    """The amount in a settings text, for checking."""
    data = decode(text)
    found = zlib.decompress(data[4:])[16:].decode("utf-8")
    marker = 'crs:DenoiseLumaAmount="'
    if marker not in found:
        return None
    return int(found.split(marker, 1)[1].split('"', 1)[0])


def settings(amount: int, width: int, height: int,
             area: tuple[int, int, int, int] | None = None) -> dict:
    """What goes into the XMP file. width and height: the whole RAW picture as the sensor
    lies; area: top, left, bottom, right of the part Lightroom shows by default."""
    digest, text = table(amount)
    top, left, bottom, right = area or (0, 0, height, width)
    bounds = {}
    for side in ("Src", "Dst"):
        bounds.update({f"{side}BoundsTop": 0, f"{side}BoundsLeft": 0,
                       f"{side}BoundsBottom": height, f"{side}BoundsRight": width})
    for side in ("Src", "Dst"):
        bounds.update({f"{side}DefaultCropAreaTop": top, f"{side}DefaultCropAreaLeft": left,
                       f"{side}DefaultCropAreaBottom": bottom,
                       f"{side}DefaultCropAreaRight": right})
    return {"AllowFilters": 1, f"Table_{digest}": text,
            "FilterList": [{**FILTER, **bounds, "ShouldDeleteImagesDueToUpstream": "true",
                            "CompressedSettings": digest}]}

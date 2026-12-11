"""The single offer-time projector shared by production and truth construction."""


def pack_observation(x):
    # No provenance, metadata, bank or scores; all 1,024 observation wires.
    out = bytearray(128)
    for w in range(1024):
        bit = x.value(w)
        if type(bit) is not bool:
            raise ValueError("wire observation must be boolean")
        if bit:
            out[w // 8] |= 1 << (w % 8)
    return bytes(out)


def require_target(word):
    # Route on the TARGET word, never the candidate's origin/polarity.
    if (type(word.label) is not int or type(word.subtype) is not int
            or type(word.inhibitory) is not bool
            or (word.label, word.subtype, word.inhibitory) != (0, 0, False)):
        raise ValueError("unsupported target context")

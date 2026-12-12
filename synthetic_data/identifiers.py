"""Fictional identifiers shared by the document generator and the EHR generator.

docgen.py (the PDF corpus) and ehrgen.py (the synthetic EHR) both mint the
same kinds of identifier, so a document and the chart behind it look alike:

  * NPIs that deliberately fail the NPI check digit, so none can be a real
    provider's;
  * member ids with the payer's first three letters and nine digits;
  * random surrogate keys, ``<prefix>-<12 lowercase hex>``, never derived from a
    name, a date of birth or a member id.

Each helper draws from the caller's random.Random in exactly the order docgen
always did, so docgen's legacy output stays byte-identical for a fixed seed
(scripts/tests/test_synthetic_docgen.py pins it with a golden digest).

Pure stdlib, no I/O.
"""

from __future__ import annotations

import random
import re

# A surrogate key: a short type prefix, a hyphen, then 48 random bits as 12
# lowercase hex digits (rng.getrandbits(48)).
SURROGATE_KEY = re.compile(r"^[a-z]+-[0-9a-f]{12}$")


def surrogate_key(prefix: str, rng: random.Random) -> str:
    """``<prefix>-<12 hex>`` from 48 random bits: one getrandbits(48) call.

    A RANDOM surrogate, never a hash of an identifier. A code derived from a
    name, a birth date or a member id is pseudonymisation, not
    de-identification, and these keys are what reach the knowledge graph and
    the EHR's join keys.
    """
    return f"{prefix}-{rng.getrandbits(48):012x}"


def member_prefix(payer: str) -> str:
    """The first three letters of the payer, upper-case."""
    return "".join(ch for ch in payer.upper() if ch.isalpha())[:3]


def member_id(payer: str, rng: random.Random) -> str:
    """The payer's prefix and 9 digits: one randrange call."""
    return f"{member_prefix(payer)}{rng.randrange(10**8, 10**9)}"


def fictional_npi(rng: random.Random) -> str:
    """A 10-digit NPI-shaped id whose check digit is deliberately wrong.

    Real NPIs end in a Luhn check digit computed over "80840" + the first nine
    digits. Using any other final digit guarantees the id belongs to nobody.
    """
    body = "1" + "".join(str(rng.randrange(10)) for _ in range(8))
    return body + str((npi_check_digit(body) + 1) % 10)


def npi_check_digit(first_nine: str) -> int:
    digits = [int(d) for d in "80840" + first_nine]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (10 - total % 10) % 10


def is_valid_npi(npi: str) -> bool:
    return len(npi) == 10 and npi.isdigit() and npi_check_digit(npi[:9]) == int(npi[9])

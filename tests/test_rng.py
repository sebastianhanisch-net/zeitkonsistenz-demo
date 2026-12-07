"""Zufall: SplitMix64 mit festen Referenzwerten; die Datei ist eine Kopie der geprüften Vorlage des Website-Repos (Kopier-Test)."""

import hashlib
from pathlib import Path

import zks_rng as R

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
# SHA-256 der kopierten Datei (unverändert aus der Vorlage; die Vorlage hat keinen Import-Präfix). Ändert sich die Vorlage, wird die Kopie bewusst nachgezogen.
SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def test_splitmix64_referenzwerte_zu_zufalls_seed_0():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_gleicher_zufalls_seed_gleiche_folge_und_anderer_seed_andere_folge():
    a, b, c = R.SplitMix64(17001), R.SplitMix64(17001), R.SplitMix64(17002)
    xs = [a.random() for _ in range(5)]
    assert xs == [b.random() for _ in range(5)] and xs != [c.random() for _ in range(5)]


def test_random_liegt_in_null_bis_eins():
    r = R.SplitMix64(5)
    assert all(0.0 <= r.random() < 1.0 for _ in range(1000))


def test_kopie_stimmt_mit_der_vorlage_ueberein_falls_vorhanden():
    if not VORLAGE.is_file():
        import pytest
        pytest.skip("Vorlage nicht vorhanden (die CI hat nur diesen Ordner)")
    assert (ROOT / "zks_rng.py").read_bytes() == VORLAGE.read_bytes()


def test_kopie_hat_den_gespeicherten_hash():
    assert hashlib.sha256((ROOT / "zks_rng.py").read_bytes()).hexdigest() == SHA256

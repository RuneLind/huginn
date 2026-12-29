"""The Jira wash must leave no valid fødselsnummer behind.

Numbers are computed, never written out: a literal here would be an 11-digit
number with valid check digits in a public repo.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from main.ingest import jira as jira_ingest
from scripts.jira.fetchers.jira_fetcher import JiraFetcher
from scripts.jira.sanitizers import sanitize_jira_files
from scripts.jira.sanitizers.pii_sanitizer import PiiSanitizer

MASK = "<redacted-personnummer>"


def _number(day=10, month=1, year=80, remainder=0):
    """A valid 11-digit number for the date. `remainder` 1-3 is the 2032 rule."""
    for individual in range(100, 500):
        nine = f"{day:02d}{month:02d}{year:02d}{individual:03d}"
        digits = [int(c) for c in nine]
        k1 = (remainder - sum(a * b for a, b in zip([3, 7, 6, 1, 8, 9, 4, 5, 2], digits))) % 11
        if k1 == 10:
            continue
        k2 = -sum(a * b for a, b in zip([5, 4, 3, 2, 7, 6, 5, 4, 3, 2], digits + [k1])) % 11
        if k2 == 10:
            continue
        return f"{nine}{k1}{k2}"
    raise AssertionError("no valid number for that date")


FNR = _number()


def _wash(text):
    return PiiSanitizer().sanitize(text).sanitized_text


@pytest.mark.parametrize("before, after", [
    ("https://modapp.example/person/", "?0"),
    ("http://localhost:3000/sok/", "/?kilde=GOSY"),
    ("MEL-1234/", "."),
    ("sak #", ""),
    ("bruker_", "_kopi"),
    ("Fødselsnummer: ", "\n"),
])
def test_a_number_is_masked_whatever_stands_around_it(before, after):
    assert _wash(before + FNR + after) == before + MASK + after


@pytest.mark.parametrize("separator", [" ", "\u00a0", "-", "."])
def test_a_number_written_in_two_groups_is_masked(separator):
    assert _wash(f"fnr {FNR[:6]}{separator}{FNR[6:]} slutt") == f"fnr {MASK} slutt"


@pytest.mark.parametrize("day, month", [
    (50, 1),    # D-nummer
    (10, 41),   # Dolly, or a real H-nummer
    (10, 81),   # Tenor
    (50, 41),   # synthetic D-nummer, Dolly
    (50, 81),   # synthetic D-nummer, Tenor
])
def test_every_kind_of_number_is_masked(day, month):
    assert _wash(_number(day, month)) == MASK


@pytest.mark.parametrize("remainder", [1, 2, 3])
def test_the_check_digits_that_come_in_2032_are_known(remainder):
    assert _wash(_number(remainder=remainder)) == MASK


def test_a_birth_date_an_earlier_wash_left_is_masked():
    assert _wash(f"bruker {FNR[:6]}***** har søkt") == f"bruker {MASK} har søkt"


@pytest.mark.parametrize("text", [
    "https://github.com/navikt/x/actions/runs/12345678901",   # no valid date
    FNR[:-1] + str((int(FNR[-1]) + 1) % 10),                   # wrong check digit
    "1" + FNR,                                                 # 12 digits
    FNR + "1",
    f"{FNR[:6]}  {FNR[6:]}",                                   # two spaces
    _number(29, 2, 80).replace("290280", "290281", 1),         # not a leap year
])
def test_other_numbers_are_left_alone(text):
    assert _wash(text) == text


RUN_URL = "https://github.com/navikt/x/actions/runs/"


@pytest.mark.parametrize("text", [
    RUN_URL + FNR,
    f"[{FNR}]({RUN_URL}{FNR}/attempts/2)",                     # the link text too
    f"{RUN_URL}123/job/{FNR}?pr=4",
    f"{RUN_URL}123/attempts/2/job/{FNR}",
    f"{RUN_URL}123#summary-{FNR}",
    f"{RUN_URL}123/artifacts/{FNR}",
    f"https://api.github.com/repos/navikt/x/actions/jobs/{FNR}/logs",
    f"https://github.com/navikt/x/runs/{FNR}?check_suite_focus=true",
    f"https://github.com/navikt/x/commit/abc/checks/{FNR}",
    f"https://github.com/navikt/x/pull/1/checks?check_run_id={FNR}",
    f"https://www.notion.so/side-{'ab' * 5}{FNR}{'c' * 11}",   # 32 hex characters
    f"0A1B2C3D-0A1B-4C3D-8A1B-F{FNR}",                         # UUID
    f"0x{FNR}{'a' * 9}",                                       # 20 characters
])
def test_an_id_that_happens_to_have_valid_check_digits_is_left_alone(text):
    assert _wash(text) == text
    assert not PiiSanitizer().detect(text)


def test_a_run_link_does_not_shield_another_number():
    other = _number(11, 2, 81)
    assert _wash(f"{RUN_URL}{FNR} for {other}") == f"{RUN_URL}{FNR} for {MASK}"


@pytest.mark.parametrize("text", [
    f"abc{FNR}", f"{FNR}abc", f"person-{FNR}-a",
    f"{FNR}{'a' * 8}",                                         # 19 hex characters
    f"g{FNR}{'a' * 9}", f"{FNR}{'a' * 9}g",                    # not hex throughout
    f"{'a' * 20} {FNR}",                                       # beside a hex id
    f"{'a' * 14}{FNR[:6]} {FNR[6:]}",                          # half inside one
    f"https://github.com/navikt/x/blob/main/{FNR}.json",
    f"https://github.com/navikt/x/issues?q={FNR}",
    f"https://sak.example/runs/{FNR}",
])
def test_a_number_that_only_resembles_an_id_is_masked(text):
    assert _wash(text) == text.replace(FNR, MASK).replace(f"{FNR[:6]} {FNR[6:]}", MASK)


@pytest.mark.parametrize("stars", ["*", "**", "***"])
def test_a_birth_date_in_bold_or_italics_is_masked(stars):
    assert _wash(f"{stars}{FNR[:6]}*****{stars}") == f"{stars}{MASK}{stars}"


@pytest.mark.parametrize("text", ["123456******1234", "123456**********", "1234567*****"])
def test_other_masked_numbers_are_left_alone(text):
    assert _wash(text) == text


def test_washing_twice_changes_nothing_more():
    once = _wash(f"a {FNR[:6]}***** b {FNR} c {FNR[:6]}***** d")
    assert once == f"a {MASK} b {MASK} c {MASK} d"
    assert _wash(once) == once
    assert not PiiSanitizer().detect(once)


def test_no_finding_holds_a_digit_of_the_number():
    findings = PiiSanitizer().detect(f"{FNR} og {_number(10, 81)}")
    assert [f.category for f in findings] == ["personnummer", "synthetic-personnummer"]
    for finding in findings:
        assert finding.matched_text == finding.redacted_text == MASK
        assert finding.context == f"L1: {MASK}"


# --- the filename, which becomes the document id ----------------------------

def test_the_fetcher_washes_the_title_in_the_filename(tmp_path):
    issue = {"key": "MELOSYS-1", "id": "1", "fields": {"summary": f"Feil for {FNR[:6]} {FNR[6:]}"}}
    JiraFetcher("https://jira.example").save_issues_as_markdown([issue], str(tmp_path), {})
    assert [f.name for f in tmp_path.rglob("*.md")] == ["MELOSYS-1_Feil_for_redacted_personnummer.md"]


def test_the_ingest_route_washes_the_title_in_the_filename(tmp_path):
    request = jira_ingest.JiraIngestRequest(
        issueKey="MELOSYS-1", summary=f"Feil for {FNR}")
    jira_ingest.ingest_jira(request, sources_path=str(tmp_path))
    assert [f.name for f in tmp_path.iterdir()] == ["MELOSYS-1_Feil_for_redacted_personnummer.md"]


def test_the_ingest_route_never_renames_or_deletes_a_file(tmp_path):
    """A new name is a new document id. The batch script reports a bad name."""
    old = tmp_path / f"MELOSYS-1_Feil_for_{FNR}.md"
    old.write_text("---\nissue_key: MELOSYS-1\n---\n", encoding="utf-8")
    request = jira_ingest.JiraIngestRequest(
        issueKey="MELOSYS-1", summary="Ny tittel", description="ny tekst")
    jira_ingest.ingest_jira(request, sources_path=str(tmp_path))
    assert list(tmp_path.iterdir()) == [old]
    assert "ny tekst" in old.read_text(encoding="utf-8")


def test_the_structured_export_washes_the_epic_title_and_keeps_its_key(tmp_path):
    """The key must survive a title that starts with an email address."""
    epics = {"MELOSYS-3": ("MELOSYS-1", f"Epos {FNR}"), "MELOSYS-4": ("MELOSYS-2", "ola@firma.no")}
    fetcher = JiraFetcher("https://jira.example")
    fetcher._extract_epic = lambda fields, epic_info: epics[fields["summary"]]
    fetcher.save_issues_structured(
        [{"key": key, "id": "1", "fields": {"summary": key}} for key in epics], str(tmp_path), {})
    assert {f.name for f in tmp_path.glob("*/*") if f.is_dir()} == {
        "MELOSYS_1_Epos_redacted_personnummer", "MELOSYS_2_redacted_email"}


# --- the batch script -------------------------------------------------------

def test_the_script_washes_the_excluded_folder_too(tmp_path, monkeypatch):
    excluded = tmp_path / ".excluded"
    excluded.mkdir()
    for folder in (tmp_path, excluded):
        (folder / "MELOSYS-1_x.md").write_text(f"/person/{FNR}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--path", str(tmp_path), "--apply"])
    sanitize_jira_files.main()
    for folder in (tmp_path, excluded):
        assert (folder / "MELOSYS-1_x.md").read_text(encoding="utf-8") == f"/person/{MASK}"


def test_the_script_fails_when_a_file_cannot_be_read(tmp_path):
    """The caller stops on the exit code, so an unread file must not pass as clean."""
    (tmp_path / "a.md").write_bytes(b"\xff\xfe\xff")
    (tmp_path / "b.md").write_text(FNR, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, sanitize_jira_files.__file__, "--path", str(tmp_path), "--apply"],
        capture_output=True, text=True)
    assert run.returncode == 1
    assert (tmp_path / "b.md").read_text(encoding="utf-8") == MASK
    assert FNR not in run.stdout + run.stderr


@pytest.mark.parametrize("mode", [[], ["--apply"]])
@pytest.mark.parametrize("body", [f"tekst {FNR}", "ren tekst"])
@pytest.mark.parametrize("name", [
    f"MELOSYS-1_sak_{FNR}.md",
    f"MELOSYS-1_sak_{FNR[:6]}_{FNR[6:]}.md",    # what sanitize_filename makes of a space
    f"epos_{FNR}/MELOSYS-1.md",
])
def test_the_script_fails_on_a_number_in_a_path_and_never_prints_it(tmp_path, mode, body, name):
    """The path is the document id, and the wash does not rename files."""
    source, report = tmp_path / "source", tmp_path / "report.jsonl"
    (source / name).parent.mkdir(parents=True)
    (source / name).write_text(body, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, sanitize_jira_files.__file__, "--path", str(source),
         "--report", str(report), *mode],
        capture_output=True, text=True)
    assert run.returncode == 1
    assert name.replace(FNR, MASK).replace(f"{FNR[:6]}_{FNR[6:]}", MASK) in run.stderr
    output = run.stdout + run.stderr + report.read_text(encoding="utf-8")
    assert FNR[6:] not in output
    assert "Numbers in paths: 1" in run.stdout
    assert json.loads(report.read_text(encoding="utf-8"))["names_with_a_number"] == 1


def test_a_failed_write_keeps_the_original_and_goes_on(tmp_path, monkeypatch):
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(FNR, encoding="utf-8")
    real_write = Path.write_text

    def full_disk(self, data, **kwargs):
        real_write(self, "" if "a.md" in self.name else data, **kwargs)
        if "a.md" in self.name:
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", full_disk)
    stats = sanitize_jira_files.scan_directory(tmp_path, PiiSanitizer(), apply=True)
    assert {f.name: f.read_text(encoding="utf-8") for f in tmp_path.iterdir()} == \
        {"a.md": FNR, "b.md": MASK}
    assert (stats["files_unwritable"], stats["files_modified"]) == (1, 1)


def test_the_script_fails_when_a_file_cannot_be_written(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text(FNR, encoding="utf-8")
    monkeypatch.setattr(sanitize_jira_files.os, "replace", _refuse)
    monkeypatch.setattr(sys, "argv", ["x", "--path", str(tmp_path), "--apply"])
    with pytest.raises(SystemExit) as stop:
        sanitize_jira_files.main()
    assert stop.value.code == 1


def _refuse(*_args):
    raise PermissionError(13, "Permission denied")


def test_a_washed_file_keeps_its_mtime_and_mode(tmp_path):
    """The incremental index update selects files by mtime."""
    path = tmp_path / "a.md"
    path.write_text(FNR, encoding="utf-8")
    path.chmod(0o640)
    os.utime(path, (1_700_000_000, 1_700_000_000))
    sanitize_jira_files.scan_directory(tmp_path, PiiSanitizer(), apply=True)
    assert path.read_text(encoding="utf-8") == MASK
    assert (path.stat().st_mtime, path.stat().st_mode & 0o777) == (1_700_000_000, 0o640)

from gui.tasks import utils


class FakeResult:
    stdout = "C:/data"


def test_browse_folder_has_no_timeout(monkeypatch):
    used = {}

    def fake_run(cmd, **kwargs):
        used.update(kwargs)
        return FakeResult()

    monkeypatch.setattr(utils.sys, "platform", "win32")
    monkeypatch.setattr(utils, "is_wsl", lambda: False)
    monkeypatch.setattr(utils.subprocess, "run", fake_run)

    assert utils.browse_folder() == "C:/data"
    assert "timeout" not in used


def test_browse_file_has_no_timeout(monkeypatch):
    used = {}

    def fake_run(cmd, **kwargs):
        used.update(kwargs)
        return FakeResult()

    monkeypatch.setattr(utils.sys, "platform", "win32")
    monkeypatch.setattr(utils, "is_wsl", lambda: False)
    monkeypatch.setattr(utils.subprocess, "run", fake_run)

    assert utils.browse_file() == "C:/data"
    assert "timeout" not in used
